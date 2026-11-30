import torch

mem_key = ['mem_q', 'mem_id_q', 'style_k', 'style_v', 'id_k', 'id_v', 'lam']


def make_optimizer(cfg, model, center_criterion):
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        lr = cfg.SOLVER.BASE_LR
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        print('optimize key: ', key)
        if "bias" in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.BIAS_LR_FACTOR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        if 'lora_B' in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.LORA_LR_FACTOR
            print('multi lr {} times for {}'.format(cfg.SOLVER.LORA_LR_FACTOR, key))
        if cfg.SOLVER.LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = cfg.SOLVER.BASE_LR * 2
                print('Using two times learning rate for fc ')

        # for mk in mem_key:
        #     if mk in key:
        #         lr = cfg.SOLVER.BASE_LR * cfg.PREFIX.LR
        #         weight_decay = cfg.PREFIX.WD
        #         print('Using {} times learning rate for {} '.format(cfg.PREFIX.LR, key))

        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    # for key, value in erf_func.named_parameters():
    #     if not value.requires_grad:
    #         continue
    #     lr = cfg.SOLVER.BASE_LR * cfg.ETF.LR_FACTOR
    #     weight_decay = cfg.SOLVER.WEIGHT_DECAY
    #     print('optimize key: ', key)
    #     params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]


    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params, momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY,
                                      betas=(0.9, 0.999), eps=1e-8)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR)

    return optimizer, optimizer_center


def make_optimizer_for_finetune(cfg, model, center_criterion):
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        lr = cfg.SOLVER.BASE_LR
        weight_decay = cfg.SOLVER.WEIGHT_DECAY

        if "bias" in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.BIAS_LR_FACTOR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        if cfg.SOLVER.LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = cfg.SOLVER.BASE_LR * 2
                print('Using two times learning rate for fc ')

        for mk in mem_key:
            if mk in key:
                lr = cfg.SOLVER.BASE_LR * cfg.PREFIX.LR
                weight_decay = cfg.PREFIX.WD
                print('Using {} times learning rate for {} '.format(cfg.PREFIX.LR, key))

        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params, momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR)

    return optimizer, optimizer_center

def make_dual_pissa_optimizer(cfg, model, center_criterion):
    params_retain = []
    params_forget = []

    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue

        lr = cfg.SOLVER.BASE_LR
        wd = cfg.SOLVER.WEIGHT_DECAY

        print("Optimize key:", key)

        if "bias" in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.BIAS_LR_FACTOR
            wd = cfg.SOLVER.WEIGHT_DECAY_BIAS

        # PiSSA 专属：调 s 的学习率
        if "s_r" in key or "s_f" in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.LORA_LR_FACTOR

        if cfg.SOLVER.LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = cfg.SOLVER.BASE_LR * 2

        # ---------------- 分流 ----------------
        if "s_r" in key:
            params_retain.append({"params": [value], "lr": lr, "weight_decay": wd})
            print(f"[RETAIN] {key:50s} | lr={lr:.2e}")
        elif "s_f" in key:
            params_forget.append({"params": [value], "lr": lr, "weight_decay": wd})
            print(f"[FORGET] {key:50s} | lr={lr:.2e}")
        else:
            # 共享参数（classifier / bias 等）
            params_retain.append({"params": [value], "lr": lr, "weight_decay": wd})
            print(f"[SHARED] {key:50s} | lr={lr:.2e}")

    # ---------------- Optimizers ----------------
    if cfg.SOLVER.OPTIMIZER_NAME == "AdamW":
        optimizer_retain = torch.optim.AdamW(
            params_retain, betas=(0.9, 0.999), eps=1e-8
        )
        optimizer_forget = torch.optim.AdamW(
            params_forget, betas=(0.9, 0.999), eps=1e-8
        )
    else:
        optimizer_retain = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params_retain)
        optimizer_forget = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params_forget)

    optimizer_center = torch.optim.SGD(
        center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR
    )

    return optimizer_retain, optimizer_forget, optimizer_center

def make_dual_optimizer(cfg, model, center_criterion):
    """创建两个优化器：retain/forget 分支独立优化"""
    params_retain = []
    params_forget = []

    for key, value in model.named_parameters():
        # if value.requires_grad:
        # print("[TRAIN]", key, value.shape)
        if not value.requires_grad:
            continue

        lr = cfg.SOLVER.BASE_LR
        weight_decay = cfg.SOLVER.WEIGHT_DECAY

        # 基础打印
        print('Optimize key: ', key)

        if "bias" in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.BIAS_LR_FACTOR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS

        if 'lora_B' in key:
            lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.LORA_LR_FACTOR

        if cfg.SOLVER.LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = cfg.SOLVER.BASE_LR * 2

        # 根据 param 名称分配到 retain 或 forget optimizer
        if 'lora_A_r' in key or 'lora_B_r' in key:
            params_retain.append({"params": [value], "lr": lr, "weight_decay": weight_decay})
            print(f"[RETAIN] Param: {key:60s} | LR={lr:.2e} | WD={weight_decay:.2e}")
        elif 'lora_A_f' in key or 'lora_B_f' in key:
            params_forget.append({"params": [value], "lr": lr, "weight_decay": weight_decay})
            print(f"[FORGET] Param: {key:60s} | LR={lr:.2e} | WD={weight_decay:.2e}")
        else:
            # 如果其他参数需要共享优化器，可添加到 retain 或另建 optimizer
            params_retain.append({"params": [value], "lr": lr, "weight_decay": weight_decay})
            print(f"[SHARED] Param: {key:60s} | LR={lr:.2e} | WD={weight_decay:.2e}")

    # 创建两个 optimizer
    if cfg.SOLVER.OPTIMIZER_NAME == 'SGD':
        optimizer_retain = torch.optim.SGD(params_retain, momentum=cfg.SOLVER.MOMENTUM)
        optimizer_forget = torch.optim.SGD(params_forget, momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == 'AdamW':
        # optimizer_retain = torch.optim.AdamW(params_retain, betas=(0.9, 0.999), eps=1e-8)
        optimizer_retain = torch.optim.AdamW(params_retain, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY,
                                      betas=(0.9, 0.999), eps=1e-8)
        optimizer_forget = torch.optim.AdamW(params_forget, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY,
                                             betas=(0.9, 0.999), eps=1e-8)
    else:
        optimizer_retain = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params_retain)
        optimizer_forget = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params_forget)

    # center_criterion optimizer（如有需要可单独维护）
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR)

    return optimizer_retain, optimizer_forget, optimizer_center