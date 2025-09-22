
import argparse
from pathlib import Path
import os
from tqdm import tqdm
import numpy as np
import zipfile
from svpp_process import valid_label, valid_label2
import cv2
import json
from joblib import Parallel, delayed

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_root', default='/mnt/fillipo/yaowei/svpp_segmentation_data/', type= Path)
    parser.add_argument('--pred_root', default='/mnt/fillipo/huangyue/svpp/align_depth/depth-pro', type=Path)
    args = parser.parse_args()
    return args


def run(gt_root, pred_root, sc, one_scene, top=0, bottom=1):

    pred_depth_map_path = Path(pred_root / sc / one_scene)
    gt_depth_map_path = Path(gt_root / sc / one_scene / 'depth')
    mask_path = Path(gt_root / sc / one_scene / 'mask')
    if not os.path.exists(pred_depth_map_path):
        return None, [], []

    npz_file = gt_root / sc / one_scene / 'output' / 'tongsfm' / f'{one_scene}_qianwen_plus.npz'
    if not os.path.exists(npz_file) or not zipfile.is_zipfile(npz_file):
        # print(f'{scene_name} no npz file')
        return None, [], []

    instance_data = np.load(npz_file, allow_pickle=True)
    mask_list = instance_data['repre_mask_list'].item()
    filter_mask = []
    cls_name = []
    for index, (pred_mask, pred_score, pred_class, qianwen_class) in enumerate(
            zip(np.transpose(instance_data['pred_masks'], (1, 0)),
                instance_data['pred_score'],
                instance_data['pred_classes'],
                instance_data['pred_qianwen_names'])):
        if qianwen_class in valid_label or qianwen_class in valid_label2:
            filter_mask.extend(mask_list[index])
            cls_name += [str(qianwen_class) for _ in range(len(mask_list[index]))]
    filter_image_names = [image_name[0] for image_name in filter_mask]
    filter_image_masks = [image_name[1] for image_name in filter_mask]

    if len(filter_mask) == 0:
        return None, [], []

    files = os.listdir(pred_depth_map_path)
    unique_filenames = sorted(set(os.path.splitext(f)[0] for f in files))
    avg_rate = []
    cls_save = []


    for f in unique_filenames:
        if 'crop' in f: continue
        one_depth = f'{f}.npy'
        one_img = f'{f}.png'
        one_maks_path = mask_path / one_img
        mask_np = cv2.imread(one_maks_path, cv2.IMREAD_UNCHANGED)
        mask_index = filter_image_masks[filter_image_names.index(one_img)]
        mask_cls = cls_name[filter_image_names.index(one_img)]
        cls_save.append(mask_cls)
        mask_mask = np.where(mask_np == mask_index, True, False)

        # crop
        H = mask_mask.shape[0]
        start = int(H * top)
        end = int(H * bottom)
        mask_mask = mask_mask[start:end, :]
        if not mask_mask.any():
            continue
            # raise ValueError(f"Mask is empty after cropping for {one_img}")


        pred_depth = np.load(str(Path(pred_depth_map_path / one_depth)))[start:end, :]
        gt_depth = np.load(str(Path(gt_depth_map_path / one_depth)))[start:end, :]

        one_img_rate = np.mean(pred_depth[mask_mask] / gt_depth[mask_mask])
        avg_rate.append(one_img_rate)

        img = cv2.imread(str(one_maks_path).replace("mask", "images"))[start:end, :]
        masked_img = img.copy()
        masked_img[~mask_mask] = 0

        save_dir = Path("masked_results")
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(pred_depth_map_path / f'{f}_crop.png'), masked_img)

    return (np.mean(avg_rate) if avg_rate else None), unique_filenames, cls_save

def gen_one_scene(root, gt_root, pred_root, sc, one_scene, pre_load=None):

    if pre_load is not None and one_scene in pre_load:
        return None


    """封装每个场景处理逻辑，返回 (scene_name, scene_data)"""
    one_scene_scale, select_imgs, select_cls = run(gt_root, pred_root, sc, one_scene)
    if one_scene_scale is None:
        return None
    select_imgs = sorted(set(f.replace('_crop', '') for f in select_imgs))
    return one_scene, {
        'source': sc,
        'scale': float(one_scene_scale),
        'imgs': select_imgs,
        'qianwen_cls': select_cls
    }

if __name__ == "__main__":
    args = get_args()
    root_ = Path(args.gt_root)
    video_source = [ 'youtube']


    for vc in video_source:
        if vc == 'bilibili':
            root = root_
            sources = [sc for sc in os.listdir(root) if 'bilibili_' in sc]
            gt_root = args.gt_root
            pred_root = args.pred_root / 'bilibili'
        else:
            root = root_ / 'youtube'
            sources = [sc for sc in os.listdir(root) if 'group' in sc]
            sources.sort()
            sources = sources[33:]
            gt_root = args.gt_root / 'youtube'
            pred_root = args.pred_root / 'youtube'


        for sc in tqdm(sources, desc="Processing sources"):

            results = {}
            res_save_path = f'/mnt/fillipo/huangyue/svpp/align_depth/results_{vc}_{sc}.json'
            if os.path.exists(res_save_path): continue

            scenes = os.listdir(root / sc)

            # pre_load_path = f'/mnt/fillipo/huangyue/svpp/align_depth/qianwen_valid_label1/results_{vc}_{sc}.json'
            # pre_load = json.load(open(pre_load_path, 'rb'))


            processed = Parallel(n_jobs=16)(
                delayed(gen_one_scene)(root, gt_root, pred_root, sc, one_scene, pre_load=None)
                for one_scene in tqdm(scenes, desc=f"Scenes in {sc}", leave=False)
            )


            for res in processed:
                if res is None:
                    continue
                one_scene_name, scene_data = res
                results[one_scene_name] = scene_data
                print(one_scene_name, 'done')

            # 保存结果
            with open(res_save_path, "w") as f:
                json.dump(results, f, indent=4)
