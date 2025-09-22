import os
import json
from collections import defaultdict


def load_json_safe(path):
    """如果文件存在则载入，否则返回空字典"""
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}


def update_merge(res, res_):
    for one_traj, data in res.items():
        scene_id = one_traj.split('_stage_')[0]
        res_[scene_id][one_traj] = data
    return res_

if __name__ == "__main__":
    root1 = '/mnt/fillipo/huangyue/svpp/align_depth/qianwen_valid_label1/'
    root2 = '/mnt/fillipo/huangyue/svpp/align_depth/qianwen_valid_label2/'

    res_merge = defaultdict(dict)

    sources = os.listdir(root2)
    for sc in sources:
        res1 = load_json_safe(os.path.join(root1, sc))
        res2 = load_json_safe(os.path.join(root2, sc))

        update_merge(res1, res_merge)
        update_merge(res2, res_merge)


    res_merge = dict(res_merge)

    print ('Now checking ...')

    src_root1 = '/mnt/fillipo/yaowei/svpp_segmentation_data/'
    src_root2 = '/mnt/fillipo/yaowei/svpp_segmentation_data/youtube'
    search_paths = []
    search_scenes = []
    for sc1 in os.listdir(src_root1):
        if 'bilibili_' not in sc1: continue
        #search_paths.append(os.path.join(src_root1, sc1))
        search_scenes.extend(os.listdir(os.path.join(src_root1, sc1)))

    for sc2 in os.listdir(src_root2):
        if 'group_' not in sc2: continue
        # search_paths.append(os.path.join(src_root2, sc2))
        search_scenes.extend(os.listdir(os.path.join(src_root2, sc2)))


    search_scenes.sort()
    missing = []
    for sc in search_scenes:
        scene_id = sc.split('_stage_')[0]
        if scene_id not in res_merge:
            missing.append(scene_id)

    missing = list(set(missing))
    print ('Missing ', len(missing))
    print ('Valid ', len(res_merge))
    with open('/mnt/fillipo/huangyue/svpp/align_depth/merged_results.json', 'w') as f:
        json.dump(res_merge, f, indent=4)
