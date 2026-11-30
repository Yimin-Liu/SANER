import logging
import os
import time
import torch
import torch.nn as nn
import numpy as np
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from torch.cuda import amp
import torch.distributed as dist
import loralib as lora
import torch.nn.functional as F
from collections import defaultdict


def tolist_if_not(x):
    """Convert to a list."""
    if not isinstance(x, list):
        x = [x]
    return x


def get_model_names(model, names=None):
    names_real = list(model.keys())
    if names is not None:
        names = tolist_if_not(names)
        for name in names:
            assert name in names_real
        return names
    else:
        return names_real


def relabel_zero(val_loader):
    num_classes = 0
    relabel = dict()
    for n_iter, tuple_data in enumerate(val_loader):
        img, img_1, vid, cam, view = tuple_data
        for pid in vid:
            if pid.item() not in relabel:
                relabel[pid.item()] = num_classes
                num_classes = num_classes + 1

    return relabel


def relabel_zero_cam(val_loader):
    num_classes = 0
    relabel = dict()
    for n_iter, tuple_data in enumerate(val_loader):
        img, img_1, vid, cam, view = tuple_data

        for i in range(len(vid)):
            pid = vid[i].item()
            if pid not in relabel:
                relabel[pid] = dict()
            if cam[i].item() not in relabel[pid]:
                relabel[pid][cam[i].item()] = num_classes
                num_classes = num_classes + 1

    return relabel, num_classes


def attention_loss(attn, target, num_specific, weight=None):
    if not isinstance(attn, list):
        attn = [attn]

    if weight is not None and not isinstance(weight, list):
        weight = [weight]

    if weight is None:
        weight = torch.ones(len(attn)).to(attn[0].device)

    loss = torch.tensor([0.0]).to(attn[0].device)
    for i in range(len(attn)):
        nt_attn = attn[i][target.eq(0)]
        nt_attn = nt_attn.view(nt_attn.shape[0], -1, nt_attn.shape[-1]).mean(dim=1)
        logit = nt_attn[:, :-num_specific].sum(dim=1, keepdim=True)
        logit = torch.cat([logit, nt_attn[:, -num_specific:]], dim=1)
        label = torch.zeros(len(logit)).to(attn[0].device).long()
        loss_i = nn.functional.cross_entropy(logit, label)

        t_attn = attn[i][target.eq(1)]
        t_attn = t_attn.view(t_attn.shape[0], -1, t_attn.shape[-1]).mean(dim=1)
        logit = t_attn[:, -num_specific:].sum(dim=1, keepdim=True)
        logit = torch.cat([logit, t_attn[:, :-num_specific]], dim=1)

        loss_i += nn.functional.cross_entropy(logit, label)
        loss += loss_i * weight[i]

    return loss / len(attn)


def check_input(imgs, labels, cameras, views, num_instance):
    mask = torch.tensor([True] * len(labels))
    un_pure = 0
    for i in torch.unique(labels):
        if labels.eq(i).sum() > num_instance:
            all_i = labels.eq(i)
            ind = all_i.nonzero().view(-1)
            mask[ind[num_instance:]] = False
            un_pure = 1
    imgs = imgs[mask]
    labels = labels[mask]
    views = views[mask]
    cameras = cameras[mask]
    return imgs, labels, cameras, views, un_pure


def pdist(e, squared=False, eps=1e-12):
    e_square = e.pow(2).sum(dim=1)
    prod = e @ e.t()
    res = (e_square.unsqueeze(1) + e_square.unsqueeze(0) - 2 * prod).clamp(min=eps)

    if not squared:
        res = res.sqrt()

    res = res.clone()
    res[range(len(e)), range(len(e))] = 0
    return res


class RkdDistance(nn.Module):
    def forward(self, student, teacher):
        with torch.no_grad():
            t_d = pdist(teacher, squared=False)
            # mean_td = t_d[t_d>0].mean()
            # t_d = t_d / mean_td

        d = pdist(student, squared=False)
        # mean_d = d[d>0].mean()
        # d = d / mean_d

        loss = torch.nn.functional.smooth_l1_loss(d, t_d, reduction='elementwise_mean')
        return loss

class reverse_RkdDistance(nn.Module):
    def forward(self, student, teacher):
        with torch.no_grad():
            t_d = pdist(teacher, squared=False)
        d = pdist(student, squared=False)
        loss = - torch.nn.functional.smooth_l1_loss(d, t_d, reduction='elementwise_mean')
        return loss


class FeatDistance(nn.Module):
    def forward(self, student, teacher):
        loss = teacher.detach() - student
        loss = loss.pow(2).sum(dim=1)
        loss = loss.mean()
        return loss


def init_center(val_loader, model):
    num_classes = 0
    relabel = dict()
    pid_list = []
    feature = []
    for n_iter, tuple_data in enumerate(val_loader):
        img, img_1, vid, cam, view = tuple_data
        img = img.cuda()
        vid = torch.tensor(vid).cuda()
        cam = torch.tensor(cam).cuda()
        view = torch.tensor(view).cuda()
        tgt_ind = torch.ones_like(view).long().cuda()
        with torch.no_grad():
            score, feat, attn_list = model(img, vid, cam, view, tgt_ind=tgt_ind)
        feature.append(feat.cpu().detach())

        for i in range(len(vid)):
            pid = vid[i].item()
            if pid not in relabel:
                relabel[pid] = num_classes
                num_classes = num_classes + 1
            pid_list.append(relabel[pid])

    pid_list = torch.tensor(pid_list).long()
    center = []
    feature = torch.cat(feature, dim=0)
    for i in range(num_classes):
        center.append(feature[pid_list.eq(i)].mean(dim=0))
    center = torch.stack(center)

    return relabel, center


def part_based_graph_loss(parts_new, parts_old, mask, mode='retain'):
    """
    parts_new, parts_old: dict, {part_name: Tensor [N, D]}
    mask: [num_parts*N, num_parts*N]，控制loss计算的边
    mode: 'retain' 或 'forget'
    """
    f_new = torch.cat(parts_new, dim=0)
    f_old = torch.cat(parts_old, dim=0)

    d_new = pdist(f_new, squared=False)
    with torch.no_grad():
        d_old = pdist(f_old, squared=False)

    num_parts = len(parts_new)
    num_samples = parts_new[0].size(0)

    if mode == 'retain':
        diff = F.smooth_l1_loss(d_new, d_old, reduction='none')
        masked_diff = diff * mask
        block_losses = []
        for i in range(num_parts):
            start = i * num_samples
            end = start + num_samples
            block = masked_diff[start:end, start:end]
            block_mask = mask[start:end, start:end]
            block_loss = block.sum() / (block_mask.sum())
            block_losses.append(block_loss)
        loss = torch.stack(block_losses).sum()
    elif mode == 'forget':
        # margin = 2.0
        diff = torch.abs(d_new - d_old)
        margin = 2.0  # 或者固定一个略大于平均值
        loss = F.relu(margin - diff) * mask
        loss = loss.sum() / (mask.sum() + 1e-8)
    else:
        raise ValueError("mode must be 'retain' or 'forget'")
    return loss


def build_mask(num_parts, num_samples, mode='retain'):
    total = num_parts * num_samples
    mask = torch.zeros(total, total).to(torch.device('cuda'))
    if mode == 'retain':
        # mask[:, :] = 1
        for i in range(num_parts):
            start = i * num_samples
            end = start + num_samples
            mask[start:end, start:end] = 1
    elif mode == 'forget':
        for i in range(num_parts):
            start = i * num_samples
            end = start + num_samples
            mask[start:end, start:end] = 1
    return mask

def set_trainable_lora(model, mode="retain"):
    """
    mode = "retain"  -> 只更新 retain LoRA
    mode = "forget"  -> 只更新 forget LoRA
    mode = "both"    -> 两个都更新
    """
    for name, param in model.named_parameters():
        if "lora_A_r" in name or "lora_B_r" in name:
            param.requires_grad = (mode in ["retain", "both"])
        elif "lora_A_f" in name or "lora_B_f" in name:
            param.requires_grad = (mode in ["forget", "both"])



def flip_tensor(tgt_ind, error_rate=0.2, seed=None):
    """
    tgt_ind: torch.Tensor, shape [256], values in {0,1}
    error_rate: 比如 0.2 表示 20% 翻转
    """
    if seed is not None:
        torch.manual_seed(seed)

    tgt_ind = tgt_ind.clone()
    N = tgt_ind.numel()
    num_flip = int(N * error_rate)

    # 随机选 index
    flip_idx = torch.randperm(N)[:num_flip]

    # 0 <-> 1 翻转
    tgt_ind[flip_idx] = 1 - tgt_ind[flip_idx]

    return tgt_ind

def finetune_de_reid(cfg,
                             model,
                             ema_model,
                             update_ema,
                             classifier,
                             train_loader,
                             target_train_loader,
                             val_loader,
                             optimizer_r,
                             optimizer_f,
                             scheduler_r,
                             scheduler_f,
                             scheduler_cls,
                             tgt_loss_fn,
                             num_query, local_rank,
                             relabel):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD
    #
    # classifier_criterion = nn.CrossEntropyLoss()

    save_path = os.path.join('/home/lyimin/workspace/06281/0628/', "best_forgetting_model_market1.pth") # best_forgetting_model_market.pth

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS

    lambda_ = cfg.TGT_LOSS.PROGRAD

    target_raw_id = list(relabel.keys())
    cuda_tgt_id = torch.tensor(target_raw_id).to(device).long()

    logger = logging.getLogger("transreid.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None
    if device:
        model.to(local_rank)
        ema_model.to(local_rank)
        update_ema.to(local_rank)
        classifier.to(local_rank)
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank],
                                                              find_unused_parameters=True)
            ema_model = torch.nn.parallel.DataParallel(ema_model, device_ids=[local_rank])
            update_ema = torch.nn.parallel.DataParallel(update_ema, device_ids=[local_rank])
            classifier = torch.nn.parallel.DataParallel(classifier, device_ids=[local_rank])

    loss_meter = AverageMeter()
    cls_meter = AverageMeter()
    style_meter = AverageMeter()
    style_neg = AverageMeter()
    style_pos = AverageMeter()

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler()
    target_data = iter(target_train_loader)
    if cfg.TGT_LOSS.RKD:
        reg = RkdDistance()
    else:
        reg = FeatDistance()
    reg.to(device)
    evaluator.reset()

    best_rank1 = float('inf')
    total_train_time = 0.0
    mu, sigma = None, None

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        cls_meter.reset()
        style_meter.reset()
        style_pos.reset()
        style_neg.reset()
        evaluator.reset()

        scheduler_r.step(epoch)
        scheduler_f.step(epoch)
        scheduler_cls.step(epoch)
        if 'lora' in cfg.MODEL.TRANSFORMER_TYPE:
            model.train()
            classifier.train()
            lora.mark_only_lora_as_trainable(model)
        else:
            model.train()
            classifier.train()

        ema_model.eval()

        feat_dict = defaultdict(list)

        all_retain_feats = []
        for n_iter, (img, strong_img, vid, cam, view) in enumerate(train_loader):

            img, strong_img, vid, cam, view = img.to(device), strong_img.to(device), vid.to(device), cam.to(
                device), view.to(device)
            id_label = torch.zeros_like(vid).long() - 1

            try:
                target_tuple = next(target_data)
            except:
                target_data = iter(target_train_loader)
                target_tuple = next(target_data)

            target_img, strong_tgt_img, raw_id, target_cam, target_view = target_tuple
            target_img, strong_tgt_img = target_img.to(device), strong_tgt_img.to(device)
            target_cam, target_view = target_cam.to(device), target_view.to(device)
            target_id = torch.tensor([relabel[r.item()] for r in raw_id]).long().to(device)

            total_img = torch.cat([img, target_img])
            total_id = torch.cat([id_label, target_id])
            total_cam = torch.cat([cam, target_cam])
            total_view = torch.cat([view, target_view])
            tgt_ind = torch.ones_like(total_view).long()
            tgt_ind[:len(img)] = 0
            total_strong_img = torch.cat([strong_img, strong_tgt_img])

            with amp.autocast(enabled=True):
                with torch.no_grad():
                    ema_feat = ema_model(total_img, id_label, cam, view, tgt_ind=tgt_ind)

                groundtruth = True
                if groundtruth:
                    labels = tgt_ind
                else:
                    labels = pred_labels

                score, feat, _, domain_logits = model(total_img, total_id, cam_label=total_cam,
                                                          view_label=total_view,
                                                          tgt_ind=labels)
                st_score, st_feat, _, _ = model(total_strong_img, total_id, cam_label=total_cam,
                                                    view_label=total_view,
                                                    tgt_ind=labels)

                global_feat = feat[:len(img)]  # retain features
                global_feat_ema = ema_feat[:len(img)]
                global_feat_tgt = feat[len(img):]  # forget features
                global_feat_tgt_ema = ema_feat[len(img):]

                if epoch == 1:
                    for f, i in zip(global_feat_tgt_ema, raw_id):
                        feat_dict[int(i)].append(f)
                    all_retain_feats.append(global_feat_ema.cpu())
                # ===== Forget Branch (Global) =====
                forget_tmp = tgt_loss_fn.camera_loss(
                        global_feat_tgt, target_id, target_cam, global_feat, cam
                    )

                neg_dist = F.relu(
                        cfg.TGT_LOSS.STYLE_MARGIN -
                        F.pairwise_distance(
                            F.normalize(global_feat_tgt, dim=1),
                            F.normalize(st_feat[len(img):], dim=1))
                )
                style_loss_forget = neg_dist.mean() * cfg.TGT_LOSS.STYLE
                forget_loss = (forget_tmp + style_loss_forget).mean()

                # ===== Retain Branch (Global) =====
                retain_mask = build_mask(1, global_feat.shape[0], mode="retain")
                retain_graph_loss = part_based_graph_loss(
                        [global_feat], [global_feat_ema], retain_mask, mode="retain"
                )
                cls_loss = retain_graph_loss * cfg.TGT_LOSS.REG_WEIGHT

                pos_dist = F.pairwise_distance(
                        F.normalize(global_feat, dim=1),
                        F.normalize(st_feat[:len(img)], dim=1)
                )
                style_loss_retain = pos_dist.mean() * cfg.TGT_LOSS.STYLE
                retain_loss = (cls_loss + style_loss_retain).mean()

                total_loss = forget_loss + retain_loss# + classifier_loss

                optimizer_f.zero_grad()
                optimizer_r.zero_grad()
                scaler.scale(total_loss).backward()
                scaler.step(optimizer_f)
                scaler.step(optimizer_r)
                scaler.update()

            total_loss = retain_loss.item() + forget_loss.item()

            loss_meter.update(total_loss, img.shape[0]) #+ forget_loss.item()
            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                if cfg.MODEL.DIST_TRAIN:
                    assert False
                else:
                    logger.info(
                        "Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader),
                                    loss_meter.avg, scheduler_r.get_last_lr(epoch)[0]))

        if epoch % checkpoint_period == 0:
            checkpoint_path = os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch))
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    if 'lora' in cfg.MODEL.TRANSFORMER_TYPE:
                        torch.save(lora.lora_state_dict(model, bias='lora_only'), checkpoint_path)
                    else:
                        torch.save(model.state_dict(),
                                       checkpoint_path)
            else:
                if 'lora' in cfg.MODEL.TRANSFORMER_TYPE:
                        torch.save(lora.lora_state_dict(model, bias='lora_only'), checkpoint_path)
                else:
                        torch.save(model.state_dict(),
                                   checkpoint_path)

        if epoch == 1:
            mean_dict = {id_: torch.stack(v, dim=0).mean(0) for id_, v in feat_dict.items()}
            ids = sorted(mean_dict.keys())

            mean_feats = torch.stack([mean_dict[id_] for id_ in ids], dim=0)
            forget_protos = F.normalize(mean_feats.float(), dim=1)
            retain_feats = F.normalize(torch.cat(all_retain_feats, dim=0).to(device).float(), dim=1)
            retain_scores = (retain_feats @ forget_protos.T).max(dim=1).values
            tau = retain_scores.quantile(1 - cfg.TGT_LOSS.ALPHA).item()
            del retain_feats

        end_time = time.time()
        epoch_time = end_time - start_time
        total_train_time += epoch_time
        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    model.eval()
                    for n_iter, (img, vid, camid, camids, view, _) in enumerate(val_loader):
                        with torch.no_grad():
                            img = img.to(device)
                            camids = camids.to(device)
                            view = view.to(device)
                            pid = torch.tensor(vid).long().to(device)
                            tgt_ind = pid.view(-1, 1).eq(cuda_tgt_id.view(1, -1))
                            tgt_ind = tgt_ind.sum(dim=1)
                            tgt_ind[tgt_ind > 0] = 1
                            feat = model(img, cam_label=camids, view_label=view, tgt_ind=tgt_ind.long())
                            evaluator.update((feat, vid, camid))
                    is_msmt = True
                    is_occduke = False
                    is_sysumm01 = False
                    if 'occ_duke' in cfg.DATASETS.NAMES:
                        is_occduke = True
                        is_msmt = False
                    if 'sysu' in cfg.DATASETS.NAMES:
                        is_sysumm01 = True
                        is_msmt = False
                    if 'market' in cfg.DATASETS.NAMES:
                        is_msmt = False
                    cmc, mAP, target_cmc, target_mAP, set_cmc, set_mAP, conv_cmc, conv_mAP, labels = evaluator.split_compute(
                        target_raw_id, is_msmt, is_occduke, is_sysumm01)
                    logger.info("Validation Results - Epoch: {}".format(0))
                    logger.info("Performance on non-target persons ")
                    logger.info("mAP: {:.1%}".format(mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                    logger.info("Performance on target persons (individual verification) ")
                    logger.info("mAP: {:.1%}".format(target_mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, target_cmc[r - 1]))
                    logger.info("Performance on target persons (simple cross verification) ")
                    logger.info("mAP: {:.1%}".format(set_mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, set_cmc[r - 1]))
                    logger.info("Performance on target persons (conventional verification) ")
                    logger.info("mAP: {:.1%}".format(conv_mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, conv_cmc[r - 1]))

                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            else:
                model.eval()
                ema_model.eval()
                classifier.eval()
                is_msmt = False
                total_time = 0.0
                total_samples = 0
                torch.cuda.synchronize()
                start = time.time()
                for n_iter, (img, vid, camid, camids, view, _) in enumerate(val_loader):
                    all_target = []
                    if is_msmt:
                        with open('./data/msmt17/target_person.txt', "r") as file:
                            lines = file.readlines()
                        for temp_1, temp_info in enumerate(lines):
                            pp, pid = temp_info.split(' ')
                            all_target.append(int(pid))
                    else:
                        with open('./data/market1501/target_person.txt', "r") as file:
                            lines = file.readlines()
                        for temp_1, temp_info in enumerate(lines):
                            pp, pid = temp_info.split(' ')
                            all_target.append(int(pid))
                    all_target = torch.tensor(all_target).long().unique().cuda()

                    with torch.no_grad():
                        img = img.to(device)
                        camids = camids.to(device)
                        view = view.to(device)

                        pid = torch.tensor(vid).long().to(device)
                        tgt_ind = pid.view(-1, 1).eq(all_target.view(1, -1))
                        tgt_ind = tgt_ind.sum(dim=1)

                        val_feats = ema_model(img, cam_label=camids, view_label=view)
                        val_feats = F.normalize(val_feats, dim=1)

                        sim = val_feats @ forget_protos.T  # [B, Kf]

                        max_sim, _ = sim.max(dim=1)
                        pred_labels = (max_sim >= tau).long()  # 1 = forget, 0 = 非 forget

                        total_samples += img.size(0)
                        feat = model(img, cam_label=camids, view_label=view, tgt_ind=pred_labels)
                        evaluator.update((feat, vid, camid, pred_labels))
                        torch.cuda.synchronize()

                is_msmt = True
                is_occduke = False
                is_sysumm01 = False
                if 'occ_duke' in cfg.DATASETS.NAMES:
                    is_occduke = True
                    is_msmt = False
                if 'sysu' in cfg.DATASETS.NAMES:
                    is_sysumm01 = True
                    is_msmt = False
                if 'market' in cfg.DATASETS.NAMES:
                    is_msmt = False
                cmc, mAP, target_cmc, target_mAP, set_cmc, set_mAP, conv_cmc, conv_mAP, labels = evaluator.split_compute(
                    target_raw_id, is_msmt, is_occduke, is_sysumm01)

                logger.info("Validation Results - Epoch: {}".format(0))
                logger.info("Performance on non-target persons ")
                logger.info("mAP: {:.1%}".format(mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                logger.info("Performance on target persons (individual verification) ")
                logger.info("mAP: {:.1%}".format(target_mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, target_cmc[r - 1]))
                logger.info("Performance on target persons (simple cross verification) ")
                logger.info("mAP: {:.1%}".format(set_mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, set_cmc[r - 1]))
                logger.info("Performance on target persons (conventional verification) ")
                logger.info("mAP: {:.1%}".format(conv_mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, conv_cmc[r - 1]))
                    if r == 1:  # 只记录 Rank-1
                        if conv_cmc[r - 1] < best_rank1:  # 越小越好
                            best_rank1 = conv_cmc[r - 1]
                            torch.save(model.state_dict(), save_path)

                            h = int(total_train_time // 3600)
                            m = int((total_train_time % 3600) // 60)
                            s = int(total_train_time % 60)

                            logger.info(
                                f"New best model at epoch {epoch}: Rank-1={best_rank1:.1%}, "
                                f"Elapsed Time={h:02d}:{m:02d}:{s:02d}"
                            )

                torch.cuda.empty_cache()
            logger.info("Best Rank-1: {:.1%}".format(best_rank1))
