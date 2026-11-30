import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
sharing_strategy = "file_system"
torch.multiprocessing.set_sharing_strategy(sharing_strategy)

def set_worker_sharing_strategy(worker_id: int) -> None:
    torch.multiprocessing.set_sharing_strategy(sharing_strategy)

from .bases import ImageDataset
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySampler#, RandomCameraIdentitySampler
# from .dukemtmcreid import DukeMTMCreID
from .market1501 import Market1501, TargetMarket1501
from .msmt17 import MSMT17, TargetMSMT17
from .sampler_ddp import RandomIdentitySampler_DDP#, RandomCameraIdentitySampler_DDP
import torch.distributed as dist
# from .occ_duke import OCC_DukeMTMCreID
# from .vehicleid import VehicleID
# from .veri import VeRi
# from .randaugment import RandAugmentMC, MutualTransform
# from .vpd_augmentation import MutualTransformVPD
# from .sysu_mm01 import SysuMM01, TargetSysuMM01
# from .occ_duke import OCC_DukeMTMCreID, TargetOCC_DukeMTMCreID
# from .occ_duke_v2 import OCC_DukeMTMCreIDV2, TargetOCC_DukeMTMCreIDV2

__factory = {
    'market1501': Market1501,
    # 'dukemtmc': DukeMTMCreID,
    'msmt17': MSMT17,
    # 'occ_duke': OCC_DukeMTMCreID,
    # 'occ_duke_v2': OCC_DukeMTMCreIDV2,
    # 'target_occ_duke': TargetOCC_DukeMTMCreID,
    # 'target_occ_duke_v2': TargetOCC_DukeMTMCreIDV2,
    # 'veri': VeRi,
    # 'VehicleID': VehicleID,
    'target_msmt17': TargetMSMT17,
    'target_market1501': TargetMarket1501,
    # 'sysu_mm01': SysuMM01,
    # 'target_sysu_mm01': TargetSysuMM01
}


def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    imgs, pids, camids, viewids , _ = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, viewids,

def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths

def make_dataloader_for_pretrain(cfg, target=False):
    train_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
            # RandomErasing(probability=cfg.INPUT.RE_PROB, mean=cfg.INPUT.PIXEL_MEAN)
        ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS

    IMS_PER_BATCH = cfg.SOLVER.IMS_PER_BATCH
    NUM_INSTANCE = cfg.DATALOADER.NUM_INSTANCE
    prefix = ''

    dataset = __factory[prefix + cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR)

    train_set = ImageDataset(dataset.train, train_transforms)
    num_classes = dataset.num_train_pids
    cam_num = dataset.num_train_cams
    view_num = dataset.num_train_vids

    if 'triplet' in cfg.DATALOADER.SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            print('DIST_TRAIN START')
            mini_batch_size = IMS_PER_BATCH // dist.get_world_size()
            data_sampler = RandomIdentitySampler_DDP(dataset.train, IMS_PER_BATCH, NUM_INSTANCE)
            batch_sampler = torch.utils.data.sampler.BatchSampler(data_sampler, mini_batch_size, True)
            train_loader = torch.utils.data.DataLoader(
                train_set,
                num_workers=num_workers,
                batch_sampler=batch_sampler,
                collate_fn=train_collate_fn,
                pin_memory=cfg.DATALOADER.PIN_MEMORY,
                worker_init_fn=set_worker_sharing_strategy
            )
        else:
            train_loader = DataLoader(
                    train_set, batch_size=IMS_PER_BATCH,
                    sampler=RandomIdentitySampler(dataset.train, IMS_PER_BATCH, NUM_INSTANCE),
                    num_workers=num_workers, collate_fn=train_collate_fn, worker_init_fn=set_worker_sharing_strategy
            )
    elif cfg.DATALOADER.SAMPLER == 'softmax':
        print('using softmax sampler')
        train_loader = DataLoader(
            train_set, batch_size=IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
            collate_fn=train_collate_fn, worker_init_fn=set_worker_sharing_strategy
        )
    else:
        print('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))

    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)
    cf = val_collate_fn

    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers, drop_last=False,
        collate_fn=cf, pin_memory=cfg.DATALOADER.PIN_MEMORY, worker_init_fn=set_worker_sharing_strategy
    )


    return train_loader, val_loader, len(dataset.query), num_classes, cam_num, view_num


def make_dataloader_for_target(cfg, target=True):
    train_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
            # RandomErasing(probability=cfg.INPUT.RE_PROB, mean=cfg.INPUT.PIXEL_MEAN)
        ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS

    IMS_PER_BATCH = cfg.SOLVER.IMS_PER_BATCH
    NUM_INSTANCE = cfg.DATALOADER.NUM_INSTANCE
    prefix = 'target_'

    # dataset = __factory[prefix + 'market1501'](root=cfg.DATASETS.ROOT_DIR)
    # data_name = 'occ_duke'
    data_name = cfg.DATASETS.NAMES
    dataset = __factory[prefix + data_name](root=cfg.DATASETS.ROOT_DIR)

    train_set = ImageDataset(dataset.train, train_transforms)
    val_set = train_set
    cf = train_collate_fn

    train_val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=2, drop_last=False,
        collate_fn=cf, pin_memory=cfg.DATALOADER.PIN_MEMORY, worker_init_fn=set_worker_sharing_strategy
    )

    dataset = __factory[data_name](root=cfg.DATASETS.ROOT_DIR)
    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)
    cf = val_collate_fn
    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=2, drop_last=False,
        collate_fn=cf, pin_memory=cfg.DATALOADER.PIN_MEMORY, worker_init_fn=set_worker_sharing_strategy
    )



    return train_val_loader, val_loader, len(dataset.query)
