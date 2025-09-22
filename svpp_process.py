
import os
import argparse
from pathlib import Path
import numpy as np
import depth_pro
from PIL import Image
from matplotlib import pyplot as plt
import PIL.Image
from tqdm import tqdm
import zipfile
import torch

valid_label = ['bed', 'couch', 'armchair']
valid_label2 = ['bathroom vanity', 'toilet', 'chair', 'table', 'desk', 'refrigerator', 'dining table', 'stool', 'kitchen cabinet']

def depth_estimate(image_path, model, transform):
    """
    Estimate depth for a single image using a preloaded model and transform.
    """
    # Load and preprocess an image.
    image, _, f_px = depth_pro.load_rgb(image_path)
    image = transform(image)

    # Run inference.
    prediction = model.infer(image, f_px=f_px)
    depth = prediction["depth"]  # Depth in [m].
    return depth.detach().cpu().numpy().squeeze()  # focallength_px not needed if only using depth

def run(args, scene_source, scene_name, model, transform):
    scene_root = Path(args.data_root / 'youtube' / scene_source / scene_name)
    npz_file = scene_root /  'output' / 'tongsfm' / f'{scene_name}_qianwen_plus.npz'


    if not os.path.exists(npz_file) or not zipfile.is_zipfile(npz_file):
        # print(f'{scene_name} no npz file')
        return

    instance_data = np.load(npz_file, allow_pickle=True)
    mask_list = instance_data['repre_mask_list'].item()

    filter_mask = []
    for index, (pred_mask, pred_score, pred_class, qianwen_class) in enumerate(
            zip(np.transpose(instance_data['pred_masks'], (1, 0)),
                instance_data['pred_score'],
                instance_data['pred_classes'],
                instance_data['pred_qianwen_names'])):
        if qianwen_class in valid_label or qianwen_class in valid_label:
            filter_mask.extend(mask_list[index])

    filter_image_names = [image_name[0] for image_name in filter_mask]
    filter_image_scores = [image_name[2] for image_name in filter_mask]

    # Sort by score descending
    sorted_pairs = sorted(zip(filter_image_scores, filter_image_names), reverse=True)

    # todo check in here!!

    if len(sorted_pairs) == 0:
        print('!!!!!!!!', scene_root)
        return
    print ('processing ', scene_root)
    _, filter_image_names_sorted = zip(*sorted_pairs)
    filter_image_names_sorted = list(filter_image_names_sorted)

    selected_images = [scene_root / 'images' / img for img in filter_image_names_sorted[:5]]

    for img_path in selected_images:
        pred_save_path = Path(args.save_root /scene_source / scene_name / img_path.name.replace('.png', '.npy') )
        if os.path.exists(pred_save_path): continue
        pred_depth = depth_estimate(img_path, model, transform)
        os.makedirs(os.path.dirname(pred_save_path), exist_ok=True)
        np.save(pred_save_path, pred_depth)

        inverse_depth = 1 / pred_depth
        # Visualize inverse depth instead of depth, clipped to [0.1m;250m] range for better visualization.
        max_invdepth_vizu = min(inverse_depth.max(), 1 / 0.1)
        min_invdepth_vizu = max(1 / 250, inverse_depth.min())
        inverse_depth_normalized = (inverse_depth - min_invdepth_vizu) / (
            max_invdepth_vizu - min_invdepth_vizu
        )

        color_map_output_file = Path(
            args.save_root/ scene_source / scene_name / img_path.name)
        cmap = plt.get_cmap("turbo")
        color_depth = (cmap(inverse_depth_normalized)[..., :3] * 255).astype(
            np.uint8
        )

        PIL.Image.fromarray(color_depth).save(
            color_map_output_file, format="JPEG", quality=90
        )

        # print(f'Done depth estimation for {img_path.name}')


def data_check(root, pred_root, sc, one_scene):

    raw_path = root / sc / one_scene
    pred_path = pred_root / sc / one_scene

    npz_file = raw_path / 'output' / 'tongsfm' / f'{one_scene}_qianwen_plus.npz'

    if not os.path.exists(npz_file) or not zipfile.is_zipfile(npz_file):
        # print(f'{npz_file} no npz file')
        return

    if not os.path.exists(str(pred_path)):
        run(args, sc, one_scene, model, transform)
        # print ('Processing done ', pred_path)



def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='/mnt/fillipo/yaowei/svpp_segmentation_data', type= Path)
    parser.add_argument('--save_root', default='/mnt/fillipo/huangyue/svpp/align_depth/depth-pro', type=Path)
    args = parser.parse_args()
    return args



if __name__ == "__main__":
    args = get_args()

    # Load model once
    device = "cuda" if torch.cuda.is_available else "cpu"
    model, transform = depth_pro.create_model_and_transforms(device= device)
    model.eval()

    video_source = ['youtube']
    root = Path(args.data_root)


    for vs in video_source:
        if vs == 'bilibili':
            sources = [sc for sc in os.listdir(root) if 'bilibili_' in sc]
            sources.sort()

        else:
            root = root / 'youtube'
            sources = [sc for sc in os.listdir(root) if 'group' in sc]
            sources.sort()
            sources = sources[30:]
        args.save_root = Path(args.save_root / vs)
        for sc in sources: #tqdm(sources, desc="Processing sources"):
            # if 'youtube_' not in sc: continue
            if '.txt' in sc: continue
            scenes = os.listdir(root / sc)
            for one_scene in scenes: #tqdm(scenes, desc=f"Scenes in {sc}", leave=False):
                data_check(root, args.save_root, sc, one_scene)
                # run(args, sc, one_scene, model, transform)


