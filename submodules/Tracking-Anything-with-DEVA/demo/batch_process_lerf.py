import os
import shutil
import time
from os import path
from argparse import ArgumentParser
import json
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
import numpy as np

from deva.inference.inference_core import DEVAInferenceCore
from deva.inference.data.simple_video_reader import SimpleVideoReader, no_collate
from deva.inference.result_utils import ResultSaver
from deva.inference.eval_args import add_common_eval_args, get_model_and_config
from deva.inference.demo_utils import flush_buffer
from deva.ext.ext_eval_args import add_ext_eval_args, add_auto_default_args
from deva.ext.automatic_sam import get_sam_model
from deva.ext.automatic_processor import process_frame_automatic as process_frame

def run_deva_inference(deva_model, sam_model, cfg, args, is_gray):
    video_reader = SimpleVideoReader(cfg['img_path'])
    loader = DataLoader(video_reader, batch_size=None, collate_fn=no_collate, num_workers=8)
    out_path = cfg['output']

    vid_length = len(loader)
    cfg['enable_long_term_count_usage'] = (
        cfg['enable_long_term']
        and (vid_length / (cfg['max_mid_term_frames'] - cfg['min_mid_term_frames']) *
             cfg['num_prototypes']) >= cfg['max_long_term_elements'])

    deva = DEVAInferenceCore(deva_model, config=cfg)
    deva.next_voting_frame = args.num_voting_frames - 1
    
    if is_gray:
        pass
    else:
        deva.enabled_long_id()
        
    result_saver = ResultSaver(out_path, None, dataset='demo', object_manager=deva.object_manager)

    with torch.cuda.amp.autocast(enabled=args.amp):
        for ti, (frame, im_path) in enumerate(tqdm(loader, desc="Processing frames")):
            process_frame(deva, sam_model, im_path, result_saver, ti, image_np=frame)
        flush_buffer(deva, result_saver)
    result_saver.end()

    if is_gray:
        with open(path.join(out_path, 'pred.json'), 'w') as f:
            json.dump(result_saver.video_json, f, indent=4)

def process_single_scene(dataset_path, deva_model, sam_model, cfg, args):
    print(f"\n{'='*50}\nProcessing scene: {dataset_path}\n{'='*50}")
    start_time = time.time()  # 开始计时
    
    img_path = path.join(dataset_path, "vggt_results", "rgb")
    train_list = path.join(dataset_path, "train_list.txt")
    deva_output = path.join(cfg['output_base'], path.basename(dataset_path))
    filtered_img_path = path.join(dataset_path, "vggt_results", "rgb_train")

    if not path.exists(train_list):
        print(f"Error: train_list.txt not found at: {train_list}")
        return

    if path.exists(filtered_img_path):
        shutil.rmtree(filtered_img_path)
    os.makedirs(filtered_img_path, exist_ok=True)

    count = 0
    with open(train_list, 'r') as f:
        for line in f:
            fname = line.strip()
            if not fname: continue
            basename_no_ext = path.splitext(fname)[0]
            png_file = path.join(img_path, f"{basename_no_ext}.png")
            
            if path.exists(png_file):
                os.symlink(png_file, path.join(filtered_img_path, f"{basename_no_ext}.png"))
                count += 1
            else:
                print(f"Warning: training image not found: {png_file}")

    cfg['img_path'] = filtered_img_path
    cfg['output'] = deva_output

    print(">>> Running DEVA (Color mask)...")
    run_deva_inference(deva_model, sam_model, cfg, args, is_gray=False)
    
    color_anno_dir = path.join(deva_output, "Annotations_color")
    if path.exists(color_anno_dir): shutil.rmtree(color_anno_dir)
    os.rename(path.join(deva_output, "Annotations"), color_anno_dir)

    print(">>> Running DEVA (Gray mask)...")
    run_deva_inference(deva_model, sam_model, cfg, args, is_gray=True)

    final_sam_dir = path.join(dataset_path, "sam")
    os.makedirs(final_sam_dir, exist_ok=True)
    
    dest_mask = path.join(final_sam_dir, "object_mask")
    if path.exists(dest_mask): shutil.rmtree(dest_mask)
    shutil.copytree(path.join(deva_output, "Annotations"), dest_mask)
    shutil.copy2(path.join(deva_output, "pred.json"), final_sam_dir)

    shutil.rmtree(filtered_img_path)
    
    # 停止计时并保存 JSON
    extract_time = time.time() - start_time
    time_json_path = path.join(final_sam_dir, "extract_time.json")
    with open(time_json_path, 'w') as f:
        json.dump({"extract_time": extract_time}, f, indent=4)
        
    print(f"Done. Results saved to {final_sam_dir}")
    print(f"Time taken: {extract_time:.3f} seconds")

if __name__ == '__main__':
    torch.autograd.set_grad_enabled(False)
    np.random.seed(42)

    parser = ArgumentParser()
    add_common_eval_args(parser)
    add_ext_eval_args(parser)
    add_auto_default_args(parser)
    
    # 修改为接收多个路径的列表
    parser.add_argument('--dataset_paths', type=str, nargs='+', required=True, help='List of dataset paths to process')
    
    deva_model, cfg, args = get_model_and_config(parser)
    
    print("Loading SAM model...")
    sam_model = get_sam_model(cfg, 'cuda')
    print("Models loaded successfully!")

    cfg['temporal_setting'] = args.temporal_setting.lower()
    assert cfg['temporal_setting'] in ['semionline', 'online']
    cfg['output_base'] = cfg['output']

    for scene_path in args.dataset_paths:
        if path.exists(path.join(scene_path, "train_list.txt")):
            process_single_scene(scene_path, deva_model, sam_model, cfg, args)
        else:
            print(f"Skipping {scene_path}, train_list.txt not found.")
            
    print("All scenes processed successfully!")