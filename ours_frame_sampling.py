from tqdm import tqdm
import json
import argparse
import os
import pickle
import torch
import numpy as np
from typing import List
from sentence_transformers import util

def parse_arguments():
    parser = argparse.ArgumentParser(description='Extract Video Feature')

    parser.add_argument('--dataset_name', type=str, default='videomme', help='support longvideobench and videomme')
    parser.add_argument('--input_path', type=str, default='./input_files',help='your path of the input')
    parser.add_argument('--output_path', type=str, default='./output_files')
    parser.add_argument('--max_num_frames', type=int, default=32)

    return parser.parse_args()

def reduce_topk_by_mmr(top_k_indices: List[int],
                       f2t_scores: torch.Tensor,
                       f2f_scores: torch.Tensor,
                       target_size: int,
                       lambda_param: float = 0.7):
    """
    MMR selection to get target_size = k - m frames.
    lambda_param in [0,1], larger -> prefer relevance more, smaller -> prefer diversity more.
    """
    k = len(top_k_indices)

    if target_size < 1:
        return []

    pos_map = {int(idx): p for p, idx in enumerate(top_k_indices)}
    # get arrays for convenience
    tk = torch.tensor(top_k_indices, dtype=torch.long, device=f2t_scores.device)
    rel = f2t_scores.index_select(0, tk).float()  # k
    # normalize rel to [0,1] (min-max) to make lambda param meaningful
    if rel.max() - rel.min() > 1e-8:
        rel_norm = (rel - rel.min()) / (rel.max() - rel.min())
    else:
        rel_norm = torch.ones_like(rel) * 0.5

    sub_f2f = f2f_scores.index_select(0, tk).index_select(1, tk)  # k x k, similarity
    
    selected_pos = []
    # initial: pick highest relevance
    first_pos = int(torch.argmax(rel_norm).item())
    selected_pos.append(first_pos)
    
    while len(selected_pos) < target_size:
        cand_pos = [i for i in range(k) if i not in selected_pos]
        best_score = -1e9
        best_c = None
        for c in cand_pos:
            # relevance term
            r = float(rel_norm[c].item())
            # similarity to selected: use max similarity (worst redundancy)
            sims = sub_f2f[c, torch.tensor(selected_pos, dtype=torch.long, device=sub_f2f.device)]
            if sims.numel() == 0:
                max_sim = 0.0
            else:
                max_sim = float(sims.max().item())
            score = lambda_param * r - (1.0 - lambda_param) * max_sim
            if score > best_score:
                best_score = score
                best_c = c
        if best_c is None:
            break
        selected_pos.append(best_c)

    selected_indices = [int(tk[pos].item()) for pos in selected_pos]
    return sorted(selected_indices)

def seg_length_allocations(segments: List[tuple], l: int, total_length: int) -> List[int]:
    # 按长度比例分配l到每个片段，初始使用整数截断
    allocations = []
    for start, end in segments:
        segment_length = end + 1 - start
        # 计算初步分配的整数值（向下取整）
        value = (segment_length * l) // total_length
        allocations.append(value)
    
    # 计算分配值的总和与l的差值
    sum_allocations = sum(allocations)
    difference = l - sum_allocations
    
    # 如果有差值，按片段长度比例分配余数
    if difference != 0:
        # 计算每个片段可以分配的"余数权重"
        remainders = []
        for start, end in segments:
            segment_length = end + 1 - start
            # 计算余数分配权重，使用浮点数以保留精度
            remainder_weight = (segment_length / total_length) * difference
            remainders.append(remainder_weight)
        
        # 按余数权重排序，权重高的优先分配
        sorted_indices = sorted(range(len(remainders)), key=lambda i: remainders[i], reverse=True)
        
        # 分配余数，直到差值为0
        for i in sorted_indices:
            if difference == 0:
                break
            allocations[i] += 1
            difference -= 1
    return allocations

def select_frames(args, datas, scores_path, m, mmr_lambda, output_file):
    for data in tqdm(datas):        
        if args.dataset_name =="longvideobench":
            id = data["id"]
            score_path = os.path.join(scores_path, data["id"] + ".pkl")
        elif args.dataset_name =="videomme":
            id = data["videoID"]        
            score_path = os.path.join(scores_path, data["videoID"] + ".pkl")
        elif args.dataset_name =="mlvu":
            id = data["question_id"]
            score_path = os.path.join(scores_path, data["question_id"] + ".pkl")
        elif args.dataset_name =="egoschemaSubset":
            id = data["id"]
            score_path = os.path.join(scores_path, data["id"] + ".pkl")
        elif args.dataset_name =="nextqa":
            id = data["id"]
            score_path = os.path.join(scores_path, data["id"] + ".pkl")
        else:
            raise ValueError("Invalid dataset name")
        with open(score_path,'rb') as f:
            result = pickle.load(f)
        fn_out = result['frame_num']
        n_frames = len(fn_out)

        # 1. 计算相似度矩阵
        if 'f2f_score' in result:
            f2f_scores = torch.from_numpy(result['f2f_score'])
            f2t_scores = torch.from_numpy(result['f2t_score'].squeeze(0))
        elif 'text_features' in result:        
            text_features = result["text_features"]
            image_features = result["image_features"]
            f2f_scores = util.cos_sim(image_features, image_features)
            f2t_scores = util.cos_sim(text_features, image_features).squeeze(0)
        else:
            raise ValueError("Invalid result format")

        def find_non_top_k_segments(f2t_scores, f2f_scores, k):
            n = len(f2t_scores)
            
            # 获取 top-k 索引（按分数降序取前k，再升序排序）
            _, sorted_idxs = torch.sort(f2t_scores, dim=-1)
            top_k_indices = sorted_idxs[-k:].to(torch.int32).sort()[0].tolist()
            
            segments = []
            # 起始片段（第一个 top-k 之前的帧）
            if top_k_indices[0] > 0:
                segments.append((0, top_k_indices[0] - 1))
            
            # 中间片段（相邻 top-k 之间的帧）
            for i in range(1, len(top_k_indices)):
                start = top_k_indices[i-1] + 1
                end = top_k_indices[i] - 1
                if start <= end:  # 确保有有效帧
                    segments.append((start, end))
            
            # 末尾片段（最后一个 top-k 之后的帧）
            if top_k_indices[-1] < n - 1:
                segments.append((top_k_indices[-1] + 1, n - 1))

            # top-k 片段
            topk_segments = []
            if segments[0][0] > 0:
                topk_segments.append((0, segments[0][0] - 1))
            for i in range(1, len(segments)):
                start = segments[i-1][1] + 1
                end = segments[i][0] - 1
                if start <= end:
                    topk_segments.append((start, end))
            if segments[-1][1] < n - 1:
                topk_segments.append((segments[-1][1] + 1, n - 1))
            
            # 去除片段长度为0的片段
            segments = [seg for seg in segments if seg[1] - seg[0] > 0]
            
            # 如果没有segments片段，直接返回
            if len(segments) == 0:
                return top_k_indices, []
            
            # selected_indices = []
            # redundancy_topk_segments = topk_segments
            # # 从top-k 片段中选择，如果只有1帧直接选择，如果超过1帧，去除冗余。
            # for seg in topk_segments:
            #     start, end = seg
            #     if start == end:
            #         selected_indices.append(start)
            #     else:
            #         redundancy_topk_segments.append(seg)
            
            # # 如果选择的真不超过m，使用MMR选择
            # if len(selected_indices) < m:
            #     # 还能分配的top-k帧
            #     remaining_top_k_items = m - len(selected_indices)
            #     # 计算所有片段的总长度
            #     total_length = sum(end + 1 - start for start, end in redundancy_topk_segments)
            #     remaining_top_k_allocations = seg_length_allocations(redundancy_topk_segments, remaining_top_k_items, total_length)
            #     for idx, redundancy_top_k_seg in enumerate(redundancy_topk_segments):
            #         selected_indices += reduce_topk_by_mmr([indice for indice in range(redundancy_top_k_seg[0], redundancy_top_k_seg[1]+1)], \
            #                                                f2t_scores, f2f_scores, remaining_top_k_allocations[idx], lambda_param=mmr_lambda)
            
            selected_indices = reduce_topk_by_mmr(top_k_indices, f2t_scores, f2f_scores, m, lambda_param=mmr_lambda)

            # 如果两者之和小于n，直接返回topk
            if len(selected_indices) == k:
                return selected_indices, []
            else:
                l = k - len(selected_indices)
                # print(l)
                # 计算所有片段的总长度
                total_length = sum(end + 1 - start for start, end in segments)
                if len(selected_indices) + total_length < k:
                    return top_k_indices, []

                # 分配剩余的l到每个片段
                allocations = seg_length_allocations(segments, l, total_length)

                return selected_indices, [segments, allocations]                

        if n_frames <= args.max_num_frames:
            outs = fn_out
        else:
            selected_indices, segments = find_non_top_k_segments(f2t_scores, f2f_scores, args.max_num_frames)
            # def greedy_kcenter_frames(_f2f_scores: torch.Tensor, K: int) -> list:
            #     first_idx = _f2f_scores.mean(0).argmax().item() # 62.9
            #     centers = [first_idx]

            #     # Track for each frame its best (maximum) similarity to any chosen center
            #     best_sims = _f2f_scores[:, first_idx].clone()

            #     # Greedily select remaining K-1 frames
            #     for _ in range(1, K):
            #         # Pick frame with minimal best similarity (most dissimilar to all centers)
            #         next_idx = torch.argmin(best_sims).item()
            #         centers.append(next_idx)

            #         # Update best_sims: for each frame i, record max(best_sims[i], similarity to new center)
            #         sim_to_new = _f2f_scores[:, next_idx]
            #         best_sims = torch.maximum(best_sims, sim_to_new)

            #     return centers
            def greedy_kcenter_frames_modified(_f2f_scores: torch.Tensor, _f2t_scores: torch.Tensor, K: int) -> list:
                # 计算每个帧与文本的相似度，并选择最相似的帧作为第一个中心
                first_idx = _f2f_scores.mean(0).argmax().item() # 62.9
                centers = [first_idx]
                
                # 初始化每个帧到已选中心的最佳相似度，这里使用帧间相似度和帧-文本相似度差异的组合
                best_sims = (_f2t_scores - _f2t_scores[first_idx]).abs() + _f2f_scores[:, first_idx]
                
                # 贪心选择剩余的K-1个中心
                for _ in range(1, K):
                    # 选择具有最小最佳相似度的帧（即最不相似的帧）
                    next_idx = torch.argmin(best_sims).item()
                    centers.append(next_idx)
                    
                    # 更新最佳相似度：考虑新中心与每个帧的相似度
                    # 结合帧间相似度和帧-文本相似度差异
                    sim_to_new = (_f2t_scores - _f2t_scores[next_idx]).abs() + _f2f_scores[:, next_idx]
                    
                    # 更新每个帧的最佳相似度（取最大值，因为我们现在处理的是相似度而不是距离）
                    best_sims = torch.maximum(best_sims, sim_to_new)
                
                return centers
            if len(segments) != 0:
                for idx, seg in enumerate(segments[0]):
                    cov_num = segments[1][idx]
                    if cov_num == 0:
                        continue
                    indices = torch.tensor([i for i in range(seg[0], seg[1] + 1)], dtype=torch.long)
                    _f2f_scores = f2f_scores[indices.unsqueeze(1), indices.unsqueeze(0)]
                    # _, sorted_idxs = torch.sort(f2t_scores[indices], dim=-1, descending=True)
                    # first_idx = sorted_idxs[0].tolist() # 62.45
                    # if idx != len(segments[0]) - 1:
                    #     first_idx = len(indices) - 1 # 非最后一个片段，取片段的最后一个
                    # else:
                    #     first_idx = 0 # 最后一个片段，取片段的第一个 # 61.86
                    # first_idx = _f2f_scores.mean(0).argmin().item() # 62.68
                    # first_idx = _f2f_scores.mean(0).argmax().item() # 62.9
                    # first_idx = f2t_scores[indices].argmax().item()
                    # selected_indices += [indices[x] for x in greedy_kcenter_frames(_f2f_scores, cov_num)]
                    selected_indices += [indices[x] for x in greedy_kcenter_frames_modified(_f2f_scores, f2t_scores[indices], cov_num)]
                selected_indices = sorted(set(selected_indices))
            assert len(selected_indices) == args.max_num_frames
            outs = sorted([fn_out[idx] for idx in selected_indices])
        
        output_path = os.path.join(output_file, id+'.json')
        # print(output_path)
        with open(output_path,'w') as f:
            json.dump(outs, f)

def main(args):
    if args.dataset_name =="longvideobench":
       label_path = os.path.join(args.input_path,'lvb_val.json')
    elif args.dataset_name =="videomme":
       label_path = os.path.join(args.input_path,'videomme.json')
    elif args.dataset_name =="mlvu":
       label_path = os.path.join(args.input_path,'mlvu_test.json')
    elif args.dataset_name =="egoschemaSubset":
       label_path = os.path.join(args.input_path,'egoschema_Subset_test.json')
    elif args.dataset_name =="nextqa":
       label_path = os.path.join(args.input_path,'NExTQA_MC_test.json')
    else:
       raise ValueError("dataset_name: longvideobench or videomme")
    
    if os.path.exists(label_path):
        with open(label_path,'r') as f:
            datas = json.load(f)
    else:
        raise OSError("the label file does not exist")
    
    if True:
        if True:
            m = 16
            lambda_param = 0.1
            if not os.path.exists(os.path.join(args.output_path,"ours",args.dataset_name)):
                os.mkdir(os.path.join(args.output_path,"ours",args.dataset_name))
            if not os.path.exists(os.path.join(args.output_path,"ours",args.dataset_name,"exp_m_"+str(m)+"lambda_"+str(int(lambda_param*10)))):
                os.mkdir(os.path.join(args.output_path,"ours",args.dataset_name,"exp_m_"+str(m)+"lambda_"+str(int(lambda_param*10))))
            output_file = os.path.join(args.output_path,"ours",args.dataset_name,"exp_m_"+str(m)+"lambda_"+str(int(lambda_param*10)))
            
            scores_path = os.path.join(args.input_path,args.dataset_name)
            
            select_frames(args, datas, scores_path, m, lambda_param, output_file)

if __name__ == '__main__':
    args = parse_arguments()
    main(args)
