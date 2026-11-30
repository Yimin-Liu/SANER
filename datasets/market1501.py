# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import glob
import re
import torch
import os.path as osp

from .bases import BaseImageDataset
from collections import defaultdict
import pickle


def get_camid(img_path):
    img_path = img_path.split('/')[1]
    camid = int(img_path.split('_')[1][1]) - 1
    return camid


DATASET_ROOT = '/home/lyimin/workspace/data/market1501/Market-1501-v15.09.15/'
if not osp.exists(DATASET_ROOT):
    DATASET_ROOT = '/sda/yixing/Market-1501'
    print('loading market1501 from local')
assert osp.exists(DATASET_ROOT)

class Market1501(BaseImageDataset):
    """
    Market1501
    Reference:
    Zheng et al. Scalable Person Re-identification: A Benchmark. ICCV 2015.
    URL: http://www.liangzheng.org/Project/project_reid.html

    Dataset statistics:
    # identities: 1501 (+1 for background) 750
    # images: 12936 (train) + 3368 (query) + 15913 (gallery)
    """
    dataset_dir = 'market1501'

    def __init__(self, root='', verbose=True, pid_begin=0, **kwargs):
        super(Market1501, self).__init__()
        self.dataset_dir = DATASET_ROOT
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.query_dir = self.dataset_dir
        self.gallery_dir = self.dataset_dir

        self._check_before_run()

        # self.list_query_path = './data/market1501/new_query.txt'
        # self.list_gallery_path = './data/market1501/new_gallery.txt'

        self.list_query_path = './data/market1501/new_query.txt'
        self.list_gallery_path = './data/market1501/new_gallery.txt'

        bar = 600

        train = self._process_dir(self.train_dir, relabel=True)
        train_mode = 'finetune' # finetune or pretrained
        if train_mode == 'pretrained':
            train = [i for i in train if i[1] < bar] # for pretrianed
        else:
            train = [i for i in train if i[1] >= bar]  # for fine tune

        query = self._process_dir_path(self.query_dir, self.list_query_path, relabel=False)
        gallery = self._process_dir_path(self.gallery_dir, self.list_gallery_path, relabel=False)

        if verbose:
            print("=> Market1501 loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        pattern = re.compile(r'([-\d]+)_c(\d)')

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, _ = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            assert 0 <= pid <= 1501  # pid == 0 means background
            assert 1 <= camid <= 6
            camid -= 1  # index starts from 0
            if relabel: pid = pid2label[pid]

            dataset.append((img_path, pid, camid, 1))
        return dataset

    def _process_dir_path(self, dir_path, list_path, relabel=False):
        with open(list_path, 'r') as txt:
            lines = txt.readlines()
        dataset = []
        pid_container = set()
        cam_container = set()

        for img_idx, img_info in enumerate(lines):
            img_path, pid = img_info.split(' ')
            pid = int(pid)  # no need to relabel
            camid = get_camid(img_path)
            img_path = osp.join(dir_path, img_path)

            if pid == -1: continue  # junk images are just ignored
            assert 0 <= pid <= 1501  # pid == 0 means background
            assert 0 <= camid <= 5

            dataset.append((img_path, pid, camid, 1))
            pid_container.add(pid)
            cam_container.add(camid)
        print(cam_container, 'cam_container')
        # check if pid starts from 0 and increments with 1
        if 'train' in dir_path:
            for idx, pid in enumerate(pid_container):
                assert idx == pid, "See code comment for explanation"
        return dataset


class TargetMarket1501(BaseImageDataset):
    """
    Market1501
    Reference:
    Zheng et al. Scalable Person Re-identification: A Benchmark. ICCV 2015.
    URL: http://www.liangzheng.org/Project/project_reid.html

    Dataset statistics:
    # identities: 1501 (+1 for background) 750
    # images: 12936 (train) + 3368 (query) + 15913 (gallery)
    """
    dataset_dir = 'market1501'

    def __init__(self, root='', verbose=True, pid_begin=100, cam_aug=False, **kwargs):
        super(TargetMarket1501, self).__init__()
        self.dataset_dir = DATASET_ROOT
        self.train_dir = self.dataset_dir
        self.query_dir = self.dataset_dir
        self.gallery_dir = self.dataset_dir

        self._check_before_run()
        all_target = []
        with open('./data/market1501/target_person.txt', "r") as file:
            lines = file.readlines()
        for temp_1, temp_info in enumerate(lines):
            pp, pid = temp_info.split(' ')
            all_target.append(int(pid))
        all_target = torch.tensor(all_target).long().unique()
        all_target = all_target.numpy()
        self.pid_begin = pid_begin
        self.all_target = all_target[0:self.pid_begin]

        self.list_train_path = './data/market1501/target_person.txt'
        self.list_query_path = './data/market1501/target_query.txt'
        self.list_gallery_path = './data/market1501/target_gallery.txt'

        train = self._process_dir_path(self.train_dir, self.list_train_path)
        query = self._process_dir_path(self.query_dir, self.list_query_path)
        gallery = self._process_dir_path(self.gallery_dir, self.list_gallery_path)

        if verbose:
            print("=> Target Market1501 loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        pattern = re.compile(r'([-\d]+)_c(\d)')

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, _ = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            assert 0 <= pid <= 1501  # pid == 0 means background
            assert 1 <= camid <= 6
            camid -= 1  # index starts from 0
            if relabel: pid = pid2label[pid]

            dataset.append((img_path, pid, camid, 1))
        raise NotImplementedError
        return dataset

    def _process_dir_path(self, dir_path, list_path):
        with open(list_path, 'r') as txt:
            lines = txt.readlines()
        dataset = []
        pid_container = set()
        cam_container = set()

        for img_idx, img_info in enumerate(lines):
            img_path, pid = img_info.split(' ')
            pid = int(pid)  # no need to relabel
            camid = get_camid(img_path)
            img_path = osp.join(dir_path, img_path)

            if pid == -1: continue  # junk images are just ignored
            assert 0 <= pid <= 1501  # pid == 0 means background
            assert 0 <= camid <= 5
            if pid not in self.all_target:
                continue

            dataset.append((img_path, pid, camid, 1))
            pid_container.add(pid)
            cam_container.add(camid)
        print(cam_container, 'cam_container')
        return dataset


class ContinuousTargetMarket1501(BaseImageDataset):
    """
    Market1501 target split with staged train/query outputs.
    train/query are grouped by stage, gallery remains a single set.
    """
    dataset_dir = 'market1501'

    def __init__(self, root='', verbose=True, pid_begin=100, cam_aug=False, num_stages=5, **kwargs):
        super(ContinuousTargetMarket1501, self).__init__()
        self.dataset_dir = DATASET_ROOT
        self.train_dir = self.dataset_dir
        self.query_dir = self.dataset_dir
        self.gallery_dir = self.dataset_dir
        self.num_stages = int(num_stages)

        self._check_before_run()

        all_target = []
        with open('./data/market1501/target_person.txt', "r") as file:
            lines = file.readlines()
        for temp_info in lines:
            _, pid = temp_info.split(' ')
            all_target.append(int(pid))
        all_target = torch.tensor(all_target).long().unique().numpy()

        self.pid_begin = pid_begin
        self.all_target = all_target[0:self.pid_begin]
        self.stage_ids = self._build_stage_ids(self.all_target, self.num_stages)

        self.list_train_path = './data/market1501/target_person.txt'
        self.list_query_path = './data/market1501/target_query.txt'
        self.list_gallery_path = './data/market1501/target_gallery.txt'

        train_stages = self._process_dir_path_staged(self.train_dir, self.list_train_path, self.stage_ids)
        query_stages = self._process_dir_path_staged(self.query_dir, self.list_query_path, self.stage_ids)
        gallery = self._process_dir_path(self.gallery_dir, self.list_gallery_path, valid_pids=set(self.all_target))

        self.train_stages = train_stages
        self.query_stages = query_stages
        self.gallery = gallery

        # Keep flattened copies for summary/statistics.
        self.train_all = [sample for stage in self.train_stages for sample in stage]
        self.query_all = [sample for stage in self.query_stages for sample in stage]

        # Keep train/query as staged outputs as requested.
        self.train = self.train_stages
        self.query = self.query_stages

        if verbose:
            print("=> Continuous Target Market1501 loaded")
            print("stages: {}".format(len(self.stage_ids)))
            for idx, stage_data in enumerate(self.train_stages):
                pids, imgs, cams, vids = self.get_imagedata_info(stage_data)
                print("  train stage {}: pids={}, imgs={}, cams={}".format(idx, pids, imgs, cams))
            for idx, stage_data in enumerate(self.query_stages):
                pids, imgs, cams, vids = self.get_imagedata_info(stage_data)
                print("  query stage {}: pids={}, imgs={}, cams={}".format(idx, pids, imgs, cams))
            self.print_dataset_statistics(self.train_all, self.query_all, self.gallery)

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train_all)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query_all)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _build_stage_ids(self, all_target, num_stages):
        if num_stages <= 0:
            raise ValueError("num_stages must be positive, got {}".format(num_stages))
        total_ids = len(all_target)
        if total_ids == 0:
            return [set()]

        ids_per_stage = max(total_ids // num_stages, 1)
        stage_ids = []
        for i in range(num_stages):
            start = i * ids_per_stage
            end = (i + 1) * ids_per_stage if i < num_stages - 1 else total_ids
            stage_ids.append(set(all_target[start:end].tolist()))
        return stage_ids

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        pattern = re.compile(r'([-\d]+)_c(\d)')

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, _ = map(int, pattern.search(img_path).groups())
            if pid == -1:
                continue
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            if pid == -1:
                continue
            assert 0 <= pid <= 1501
            assert 1 <= camid <= 6
            camid -= 1
            if relabel:
                pid = pid2label[pid]

            dataset.append((img_path, pid, camid, 1))
        raise NotImplementedError
        return dataset

    def _process_dir_path(self, dir_path, list_path, valid_pids=None):
        with open(list_path, 'r') as txt:
            lines = txt.readlines()

        valid_pids = set(valid_pids) if valid_pids is not None else None
        dataset = []
        cam_container = set()

        for img_info in lines:
            img_path, pid = img_info.split(' ')
            pid = int(pid)
            camid = get_camid(img_path)
            full_path = osp.join(dir_path, img_path)

            if pid == -1:
                continue
            assert 0 <= pid <= 1501
            assert 0 <= camid <= 5
            if valid_pids is not None and pid not in valid_pids:
                continue

            dataset.append((full_path, pid, camid, 1))
            cam_container.add(camid)
        print(cam_container, 'cam_container')
        return dataset

    def _process_dir_path_staged(self, dir_path, list_path, stage_ids):
        stage_datasets = [[] for _ in range(len(stage_ids))]
        pid_to_stage = {}
        for stage_idx, pid_set in enumerate(stage_ids):
            for pid in pid_set:
                pid_to_stage[int(pid)] = stage_idx

        with open(list_path, 'r') as txt:
            lines = txt.readlines()

        cam_container = set()
        for img_info in lines:
            img_path, pid = img_info.split(' ')
            pid = int(pid)
            if pid == -1 or pid not in pid_to_stage:
                continue

            camid = get_camid(img_path)
            assert 0 <= pid <= 1501
            assert 0 <= camid <= 5

            full_path = osp.join(dir_path, img_path)
            stage_idx = pid_to_stage[pid]
            stage_datasets[stage_idx].append((full_path, pid, camid, 1))
            cam_container.add(camid)

        print(cam_container, 'cam_container')
        return stage_datasets
