import os
import random
from collections import defaultdict
import json
import argparse

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from torch.utils.data import DataLoader
import torchaudio
import torchaudio.transforms as AT

import numpy as np
import h5py
import PIL

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

INV_IMAGENET_MEAN = [-m for m in IMAGENET_MEAN]
INV_IMAGENET_STD = [1.0 / s for s in IMAGENET_STD]


def imagenet_preprocess():
    return T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


class Resize(object):
    def __init__(self, size, interp=PIL.Image.BILINEAR):
        if isinstance(size, tuple):
            H, W = size
            self.size = (W, H)
        else:
            self.size = (size, size)
        self.interp = interp

    def __call__(self, img):
        return img.resize(self.size, self.interp)


class VgMultimodalDataset(Dataset):
    def __init__(self, vocab, h5_path, image_dir, image_size=(256, 256),
                              normalize_images=True, max_samples=None,
                              text_h5_path=None, audio_h5_path=None, audio_dir=None,
                              audio_sample_rate=16000, max_audio_length=10.0,
                              mm_jsonl_path=None, simple_mode=False):
        super(VgMultimodalDataset, self).__init__()
        self.image_dir = image_dir
        self.audio_dir = audio_dir
        self.image_size = image_size
        self.vocab = vocab
        self.num_objects = len(vocab['object_idx_to_name'])
        self.max_samples = max_samples
        self.use_text = text_h5_path is not None
        self.use_audio = audio_h5_path is not None
        self.audio_sample_rate = audio_sample_rate
        self.max_audio_length = max_audio_length  # seconds
        self.max_audio_samples = int(audio_sample_rate * max_audio_length)
        self.use_mm = mm_jsonl_path is not None
        self.simple_mode = simple_mode  # 简化模式：只加载原始数据和统一GT，不加载各模态单独的场景图
        
        # Build reverse vocabulary for multimodal relations
        # Handle both list and dict formats
        if isinstance(vocab['object_idx_to_name'], list):
            self.object_name_to_idx = {name: idx for idx, name in enumerate(vocab['object_idx_to_name'])}
            self.pred_name_to_idx = {name: idx for idx, name in enumerate(vocab['pred_idx_to_name'])}
        else:
            self.object_name_to_idx = {name: idx for idx, name in vocab['object_idx_to_name'].items()}
            self.pred_name_to_idx = {name: idx for idx, name in vocab['pred_idx_to_name'].items()}
        
        # Name mappings for objects with spaces -> underscores
        self.name_mappings = {
            'car horn': 'car_horn',
            'chirping birds': 'chirping_birds',
            'clock alarm': 'clock_alarm',
            'clock tick': 'clock_tick',
            'door wood creaks': 'door_wood_creaks',
            'door wood knock': 'door_wood_knock',
            'keyboard typing': 'keyboard_typing',
            'pouring water': 'pouring_water',
            'sea waves': 'sea_waves',
            'glass breaking': 'glass_breaking'
        }

        transform = [Resize(image_size), T.ToTensor()]
        if normalize_images:
            transform.append(imagenet_preprocess())
        self.transform = T.Compose(transform)

        # Load multimodal data from jsonl (unified data source for paths and text)
        self.mm_data = []  # Store full jsonl data including paths and text
        if self.use_mm:
            with open(mm_jsonl_path, 'r') as f:
                for line in f:
                    data = json.loads(line.strip())
                    self.mm_data.append(data)

        # Load image h5 data (only for scene graph labels in full mode)
        self.data = {}
        if not self.simple_mode:
            with h5py.File(h5_path, 'r') as f:
                for k, v in f.items():
                    # Skip image_paths, we read from jsonl instead
                    if k != 'image_paths':
                        self.data[k] = torch.IntTensor(np.asarray(v))
            
            # Precompute global object offsets for accessing object_attributes
            # object_attributes is a global array indexed by cumulative object count
            objects_per_image = self.data['objects_per_image'].numpy()
            self.global_obj_offset = np.concatenate([[0], np.cumsum(objects_per_image)[:-1]])
        else:
            # In simple mode, we don't need h5 data
            self.global_obj_offset = None

        # Load text h5 data (only for scene graph labels in full mode)
        self.text_data = {}
        if self.use_text and not self.simple_mode:
            with h5py.File(text_h5_path, 'r') as f:
                for k, v in f.items():
                    # Skip text_descriptions, we read from jsonl instead
                    if k != 'text_descriptions':
                        self.text_data[k] = torch.IntTensor(np.asarray(v))
            # Precompute global object offsets for text
            if 'objects_per_text' in self.text_data:
                objects_per_text = self.text_data['objects_per_text'].numpy()
                self.text_global_obj_offset = np.concatenate([[0], np.cumsum(objects_per_text)[:-1]])
        else:
            self.text_global_obj_offset = None

        # Load audio h5 data (only for scene graph labels in full mode)
        self.audio_data = {}
        if self.use_audio and not self.simple_mode:
            with h5py.File(audio_h5_path, 'r') as f:
                for k, v in f.items():
                    # Skip audio_paths, we read from jsonl instead
                    if k != 'audio_paths':
                        self.audio_data[k] = torch.IntTensor(np.asarray(v))
            # Precompute global object offsets for audio
            if 'objects_per_audio' in self.audio_data:
                objects_per_audio = self.audio_data['objects_per_audio'].numpy()
                self.audio_global_obj_offset = np.concatenate([[0], np.cumsum(objects_per_audio)[:-1]])
        else:
            self.audio_global_obj_offset = None
        

    def __len__(self):
        if self.simple_mode:
            # In simple mode, use jsonl data length
            num = len(self.mm_data) if self.use_mm else 0
        else:
            num = self.data['object_names'].size(0)
        if self.max_samples is not None:
            return min(self.max_samples, num)
        return num

    def __getitem__(self, index):
        # Get image path from jsonl (unified for both modes)
        # jsonl contains path like "VG_100K/1.jpg"
        # image_dir is like "/path/to/images/"
        # So final path is "/path/to/images/VG_100K/1.jpg"
        img_relative_path = self.mm_data[index]['image_path']
        img_path = os.path.join(self.image_dir, img_relative_path)

        # Load original image to get original size
        with open(img_path, 'rb') as f:
            with PIL.Image.open(f) as pil_image:
                WW, HH = pil_image.size
                # Apply transform (resize + normalize)
                image = self.transform(pil_image.convert('RGB'))

        H, W = self.image_size

        # Load image scene graph (skip in simple mode)
        if not self.simple_mode:
            # Figure out which objects appear in relationships and which don't
            obj_idxs_with_rels = set()
            obj_idxs_without_rels = set(range(self.data['objects_per_image'][index].item()))
            for r_idx in range(self.data['relationships_per_image'][index]):
                s = self.data['relationship_subjects'][index, r_idx].item()
                o = self.data['relationship_objects'][index, r_idx].item()
                obj_idxs_with_rels.add(s)
                obj_idxs_with_rels.add(o)
                obj_idxs_without_rels.discard(s)
                obj_idxs_without_rels.discard(o)

            obj_idxs = list(obj_idxs_with_rels)
            O = len(obj_idxs)

            objs = torch.LongTensor(O).fill_(-1)
            # Load attributes for objects
            max_attrs_per_obj = 7  # 根据数据统计，最多7个属性
            attrs = torch.LongTensor(O, max_attrs_per_obj).fill_(-1)

            boxes = torch.FloatTensor([[0, 0, 1, 1]]).repeat(O, 1)
            obj_idx_mapping = {}
            global_offset = self.global_obj_offset[index]
            for i, obj_idx in enumerate(obj_idxs):
                objs[i] = self.data['object_names'][index, obj_idx].item()
                # Load attributes using global object index
                global_obj_idx = global_offset + obj_idx
                obj_attrs = self.data['object_attributes'][global_obj_idx]
                # Copy up to max_attrs_per_obj attributes
                for j in range(min(max_attrs_per_obj, obj_attrs.size(0))):
                    if obj_attrs[j] != -1:
                        attrs[i, j] = obj_attrs[j]
                x, y, w, h = self.data['object_boxes'][index, obj_idx].tolist()
                
                # Normalize bbox to [0, 1] relative to original image size
                x0 = float(x) / WW
                y0 = float(y) / HH
                x1 = float(x + w) / WW
                y1 = float(y + h) / HH
                boxes[i] = torch.FloatTensor([x0, y0, x1, y1])
                obj_idx_mapping[obj_idx] = i

            triples = []
            for r_idx in range(self.data['relationships_per_image'][index].item()):
                s = self.data['relationship_subjects'][index, r_idx].item()
                p = self.data['relationship_predicates'][index, r_idx].item()
                o = self.data['relationship_objects'][index, r_idx].item()
                s = obj_idx_mapping.get(s, None)
                o = obj_idx_mapping.get(o, None)
                if s is not None and o is not None:
                    triples.append([s, p, o])

            triples = torch.LongTensor(triples) if len(triples) > 0 else torch.LongTensor([[0, 0, 0]])
        else:
            objs, attrs, boxes, triples = None, None, None, None

        # Process text scene graph
        text_objs, text_triples = None, None
        text_description = None
        text_attrs = None
        if self.use_text:
            # Read text from jsonl (unified for both modes)
            text_description = self.mm_data[index].get('text', '')
            
            # Skip text scene graph in simple mode
            if not self.simple_mode:
                T_O = self.text_data['objects_per_text'][index].item()
                text_objs = torch.LongTensor(T_O).fill_(-1)
                text_attrs = torch.LongTensor(T_O, 7).fill_(-1)
                if 'object_attributes' in self.text_data:
                    text_global_offset = self.text_global_obj_offset[index]
                for i in range(T_O):
                    text_objs[i] = self.text_data['object_names'][index, i].item()
                    # Load text attributes if available
                    if 'object_attributes' in self.text_data:
                        global_obj_idx = text_global_offset + i
                        obj_attrs = self.text_data['object_attributes'][global_obj_idx]
                        for j in range(min(7, obj_attrs.size(0))):
                            if obj_attrs[j] != -1:
                                text_attrs[i, j] = obj_attrs[j]

                text_triples = []
                for r_idx in range(self.text_data['relationships_per_text'][index].item()):
                    s = self.text_data['relationship_subjects'][index, r_idx].item()
                    p = self.text_data['relationship_predicates'][index, r_idx].item()
                    o = self.text_data['relationship_objects'][index, r_idx].item()
                    if s < T_O and o < T_O:
                        text_triples.append([s, p, o])

                text_triples = torch.LongTensor(text_triples) if len(text_triples) > 0 else torch.LongTensor([[0, 0, 0]])

        # Process audio scene graph
        audio_objs, audio_triples = None, None
        audio_path = None
        audio_waveform = None
        audio_attrs = None
        if self.use_audio:
            # Read audio path from jsonl and resolve it against audio_dir
            # (mirrors the image_path handling above; jsonl stores a basename).
            audio_path = self.mm_data[index].get('audio_path', '')
            if audio_path and self.audio_dir and not os.path.isabs(audio_path):
                audio_path = os.path.join(self.audio_dir, audio_path)

            # Load and process audio
            try:
                waveform, sr = torchaudio.load(audio_path)
                
                # Convert to mono if stereo
                if waveform.shape[0] > 1:
                    waveform = torch.mean(waveform, dim=0, keepdim=True)
                
                # Resample if needed
                if sr != self.audio_sample_rate:
                    resampler = AT.Resample(orig_freq=sr, new_freq=self.audio_sample_rate)
                    waveform = resampler(waveform)
                
                # Truncate or pad to max length
                if waveform.shape[1] > self.max_audio_samples:
                    waveform = waveform[:, :self.max_audio_samples]
                elif waveform.shape[1] < self.max_audio_samples:
                    padding = self.max_audio_samples - waveform.shape[1]
                    waveform = torch.nn.functional.pad(waveform, (0, padding))
                
                # Remove channel dimension and convert to float32
                audio_waveform = waveform.squeeze(0).float()
                
            except Exception as e:
                print(f"Error loading audio {audio_path}: {e}")
                # Return zeros if loading fails
                audio_waveform = torch.zeros(self.max_audio_samples, dtype=torch.float32)
            
            # Skip audio scene graph in simple mode
            if not self.simple_mode:
                A_O = self.audio_data['objects_per_audio'][index].item()
                audio_objs = torch.LongTensor(A_O).fill_(-1)
                audio_attrs = torch.LongTensor(A_O, 7).fill_(-1)
                if 'object_attributes' in self.audio_data:
                    audio_global_offset = self.audio_global_obj_offset[index]
                for i in range(A_O):
                    audio_objs[i] = self.audio_data['object_names'][index, i].item()
                    # Load audio attributes if available
                    if 'object_attributes' in self.audio_data:
                        global_obj_idx = audio_global_offset + i
                        obj_attrs = self.audio_data['object_attributes'][global_obj_idx]
                        for j in range(min(7, obj_attrs.size(0))):
                            if obj_attrs[j] != -1:
                                audio_attrs[i, j] = obj_attrs[j]

                audio_triples = []
                for r_idx in range(self.audio_data['relationships_per_audio'][index].item()):
                    s = self.audio_data['relationship_subjects'][index, r_idx].item()
                    p = self.audio_data['relationship_predicates'][index, r_idx].item()
                    o = self.audio_data['relationship_objects'][index, r_idx].item()
                    if s < A_O and o < A_O:
                        audio_triples.append([s, p, o])

                audio_triples = torch.LongTensor(audio_triples) if len(audio_triples) > 0 else torch.LongTensor([[0, 0, 0]])

        # Parse multimodal relations
        all_objs, all_attrs, all_triples = None, None, None
        if self.use_mm and index < len(self.mm_data):
            relations = self.mm_data[index].get('relations', [])
            all_objs, all_attrs, all_triples = self._parse_mm_relations(relations)

        result = {
            'image': image,
            'objs': objs,
            'attrs': attrs,
            'boxes': boxes,
            'triples': triples,
            'text_description': text_description,
            'text_objs': text_objs,
            'text_attrs': text_attrs,
            'text_triples': text_triples,
            'audio_waveform': audio_waveform,
            'audio_objs': audio_objs,
            'audio_attrs': audio_attrs,
            'audio_triples': audio_triples,
            'all_objs': all_objs,
            'all_attrs': all_attrs,
            'all_triples': all_triples
        }
        
        return result
    
    def _parse_mm_relations(self, relations):
        """
        解析多模态 relations 字符串列表，转换为对象、属性和三元组
        
        格式: "subject[attr1, attr2]--predicate--object[attr3]"
        处理:
        1. 对象名称可能带数字后缀 (tree1, tree2) 表示同类对象的不同实例
        2. 对象名称可能带括号描述 (dog(playing)) 
        3. 方括号[]中是属性
        4. 应用 name_mappings 将空格转换为下划线
        
        Returns:
            all_objs: List of object indices [N]
            all_attrs: List of attribute lists [N, max_attrs]
            all_triples: List of [subject_idx, predicate_idx, object_idx]
        """
        import re
        
        obj_to_idx = {}  # 对象名（包括数字后缀）-> 局部索引
        obj_vocab_indices = []  # 对象在词汇表中的索引
        obj_attrs = []  # 每个对象的属性列表
        triples = []     # 三元组列表
        
        # Build attribute name to idx mapping
        if isinstance(self.vocab['attribute_idx_to_name'], list):
            attr_name_to_idx = {name: idx for idx, name in enumerate(self.vocab['attribute_idx_to_name'])}
        else:
            attr_name_to_idx = {name: idx for idx, name in self.vocab['attribute_idx_to_name'].items()}
        
        def extract_name_and_attrs(s):
            """
            提取对象名和属性
            例如:
            - "tree2[tall, green]" -> ("tree2", "tree", ["tall", "green"])
            - "dog(playing)[black]" -> ("dog(playing)", "dog", ["black"])
            - "chirping birds[loud]" -> ("chirping_birds", "chirping_birds", ["loud"])
            
            Returns:
                full_name: 完整名称（包括数字后缀和括号）
                vocab_name: 用于查询词汇表的名称
                attrs: 属性列表
            """
            # 分离对象名和属性
            if '[' in s:
                name_part = s.split('[')[0].strip()
                attr_part = s.split('[')[1].split(']')[0].strip()
                attrs = [a.strip() for a in attr_part.split(',') if a.strip()]
            else:
                name_part = s.strip()
                attrs = []
            
            # 去除括号中的描述 (如 "dog(playing)" -> "dog")
            base_name_with_suffix = re.sub(r'\([^)]*\)', '', name_part).strip()
            
            # 分离基础名称和数字后缀
            match = re.match(r'^(.+?)(\d*)$', base_name_with_suffix)
            if match:
                base_name = match.group(1).strip()
                suffix = match.group(2)
            else:
                base_name = base_name_with_suffix
                suffix = ''
            
            # 应用 name_mappings
            mapped_name = self.name_mappings.get(base_name, base_name)
            
            # 完整名称保留原始形式
            full_name = name_part
            vocab_name = mapped_name
            
            return full_name, vocab_name, attrs
        
        for relation in relations:
            # 解析格式: "subject[attrs]--predicate--object[attrs]"
            try:
                parts = relation.split('--')
                if len(parts) != 3:
                    continue
                
                subj_str, pred_str, obj_str = parts
                
                # 提取对象名和属性
                subj_full, subj_vocab, subj_attrs = extract_name_and_attrs(subj_str)
                obj_full, obj_vocab, obj_attrs_list = extract_name_and_attrs(obj_str)
                pred_name = pred_str.strip()
                
                # 添加到对象列表（如果还不存在）
                if subj_full not in obj_to_idx:
                    obj_to_idx[subj_full] = len(obj_vocab_indices)
                    # 查找词汇表中的索引
                    vocab_idx = self.object_name_to_idx.get(subj_vocab, None)
                    if vocab_idx is None:
                        # print(f"Warning: Object '{subj_vocab}' not found in vocabulary, using __image__ (0)")
                        vocab_idx = 0
                    obj_vocab_indices.append(vocab_idx)
                    # 转换属性为索引
                    attr_indices = [attr_name_to_idx.get(attr, -1) for attr in subj_attrs]
                    obj_attrs.append(attr_indices)
                
                if obj_full not in obj_to_idx:
                    obj_to_idx[obj_full] = len(obj_vocab_indices)
                    vocab_idx = self.object_name_to_idx.get(obj_vocab, None)
                    if vocab_idx is None:
                        # print(f"Warning: Object '{obj_vocab}' not found in vocabulary, using __image__ (0)")
                        vocab_idx = 0
                    obj_vocab_indices.append(vocab_idx)
                    # 转换属性为索引
                    attr_indices = [attr_name_to_idx.get(attr, -1) for attr in obj_attrs_list]
                    obj_attrs.append(attr_indices)
                
                # 查找谓词索引
                pred_idx = self.pred_name_to_idx.get(pred_name, 0)
                
                # 添加三元组（使用局部索引）
                local_subj_idx = obj_to_idx[subj_full]
                local_obj_idx = obj_to_idx[obj_full]
                triples.append([local_subj_idx, pred_idx, local_obj_idx])
                
            except Exception as e:
                print(f"Error parsing relation '{relation}': {e}")
                continue
        
        # 转换为 tensor
        if len(obj_vocab_indices) > 0:
            all_objs = torch.LongTensor(obj_vocab_indices)
            
            # 创建属性 tensor [N, max_attrs]，填充 -1
            max_attrs = 7  # 根据数据统计，99%对象<=4个属性，最多7个
            all_attrs_tensor = torch.LongTensor(len(obj_attrs), max_attrs).fill_(-1)
            for i, attrs in enumerate(obj_attrs):
                for j, attr_idx in enumerate(attrs):
                    if j < max_attrs:
                        all_attrs_tensor[i, j] = attr_idx
            
            all_triples = torch.LongTensor(triples) if len(triples) > 0 else torch.LongTensor([[0, 0, 0]])
        else:
            all_objs = torch.LongTensor([0])
            all_attrs_tensor = torch.LongTensor([[1, 7]]).fill_(-1)
            all_triples = torch.LongTensor([[0, 0, 0]])
        
        return all_objs, all_attrs_tensor, all_triples


def vg_collate_fn(batch):
    """
    Collate function for multimodal VG dataset.
    Returns a dictionary with:
    - Image data: imgs, objs, boxes, triples, obj_to_img, triple_to_img
    - Text data: text_descriptions, text_objs, text_triples, text_obj_to_img, text_triple_to_img
    - Audio data: audio_paths, audio_objs, audio_triples, audio_obj_to_img, audio_triple_to_img
    """
    # Process image data
    all_imgs, all_objs, all_boxes, all_triples = [], [], [], []
    all_obj_to_img, all_triple_to_img = [], []
    all_attrs = []
    all_im_info = []
    obj_offset = 0
    
    # Process text data
    obj_offset = 0
    
    # Process text data
    all_text_descriptions = []
    all_text_objs, all_text_triples = [], []
    all_text_attrs = []
    all_text_obj_to_img, all_text_triple_to_img = [], []
    text_obj_offset = 0
    
    # Process audio data
    all_audio_waveforms = []
    all_audio_objs, all_audio_triples = [], []
    all_audio_attrs = []
    all_audio_obj_to_img, all_audio_triple_to_img = [], []
    audio_obj_offset = 0
    
    # Process multimodal unified GT
    all_mm_objs, all_mm_triples = [], []
    all_mm_attrs = []
    all_mm_obj_to_img, all_mm_triple_to_img = [], []
    mm_obj_offset = 0
    
    for i, sample in enumerate(batch):
        # Image data
        img = sample['image']
        objs = sample['objs']
        attrs = sample['attrs']
        boxes = sample['boxes']
        triples = sample['triples']
        
        # Images are tensors, add batch dimension
        all_imgs.append(img[None])
        
        # Skip image scene graph if in simple mode (objs will be None)
        if objs is not None:
            O, T = objs.size(0), triples.size(0)
            all_objs.append(objs)
            all_attrs.append(attrs)
            all_boxes.append(boxes)
            triples = triples.clone()
            triples[:, 0] += obj_offset
            triples[:, 2] += obj_offset
            all_triples.append(triples)
            all_obj_to_img.append(torch.LongTensor(O).fill_(i))
            all_triple_to_img.append(torch.LongTensor(T).fill_(i))
            obj_offset += O
        
        # Text data - always collect text_description if available
        if sample['text_description'] is not None:
            all_text_descriptions.append(sample['text_description'])
        
        # Text scene graph - only if not in simple mode
        if sample['text_objs'] is not None:
            text_objs = sample['text_objs']
            text_attrs = sample['text_attrs']
            text_triples = sample['text_triples']
            
            T_O, T_T = text_objs.size(0), text_triples.size(0)
            all_text_objs.append(text_objs)
            all_text_attrs.append(text_attrs)
            text_triples = text_triples.clone()
            text_triples[:, 0] += text_obj_offset
            text_triples[:, 2] += text_obj_offset
            all_text_triples.append(text_triples)
            all_text_obj_to_img.append(torch.LongTensor(T_O).fill_(i))
            all_text_triple_to_img.append(torch.LongTensor(T_T).fill_(i))
            text_obj_offset += T_O
        
        # Audio data - always collect audio_waveform if available
        if sample['audio_waveform'] is not None:
            all_audio_waveforms.append(sample['audio_waveform'])
        
        # Audio scene graph - only if not in simple mode
        if sample['audio_objs'] is not None:
            audio_objs = sample['audio_objs']
            audio_attrs = sample['audio_attrs']
            audio_triples = sample['audio_triples']
            
            A_O, A_T = audio_objs.size(0), audio_triples.size(0)
            all_audio_objs.append(audio_objs)
            all_audio_attrs.append(audio_attrs)
            audio_triples = audio_triples.clone()
            audio_triples[:, 0] += audio_obj_offset
            audio_triples[:, 2] += audio_obj_offset
            all_audio_triples.append(audio_triples)
            all_audio_obj_to_img.append(torch.LongTensor(A_O).fill_(i))
            all_audio_triple_to_img.append(torch.LongTensor(A_T).fill_(i))
            audio_obj_offset += A_O
        
        # Multimodal unified GT
        if sample['all_objs'] is not None:
            mm_objs = sample['all_objs']
            mm_attrs = sample['all_attrs']
            mm_triples = sample['all_triples']
            
            MM_O, MM_T = mm_objs.size(0), mm_triples.size(0)
            all_mm_objs.append(mm_objs)
            all_mm_attrs.append(mm_attrs)
            mm_triples = mm_triples.clone()
            mm_triples[:, 0] += mm_obj_offset
            mm_triples[:, 2] += mm_obj_offset
            all_mm_triples.append(mm_triples)
            all_mm_obj_to_img.append(torch.LongTensor(MM_O).fill_(i))
            all_mm_triple_to_img.append(torch.LongTensor(MM_T).fill_(i))
            mm_obj_offset += MM_O
    
    # Concatenate image data - images are already tensors
    img_data = torch.cat(all_imgs)
    
    out = {
        'img_data': img_data,
    }
    
    # Add image scene graph if available (not in simple mode)
    if len(all_objs) > 0:
        out['img_objs'] = torch.cat(all_objs)
        out['img_attrs'] = torch.cat(all_attrs)
        out['img_boxes'] = torch.cat(all_boxes)
        out['img_triples'] = torch.cat(all_triples)
        out['img_obj_to_data'] = torch.cat(all_obj_to_img)
        out['img_triple_to_data'] = torch.cat(all_triple_to_img)
    
    # Add text description if available (even in simple mode)
    if len(all_text_descriptions) > 0:
        out['text_data'] = all_text_descriptions
    
    # Add text scene graph if available (not in simple mode)
    if len(all_text_objs) > 0:
        out['text_objs'] = torch.cat(all_text_objs)
        out['text_attrs'] = torch.cat(all_text_attrs)
        out['text_triples'] = torch.cat(all_text_triples)
        out['text_obj_to_data'] = torch.cat(all_text_obj_to_img)
        out['text_triple_to_data'] = torch.cat(all_text_triple_to_img)
    
    # Add audio waveform if available (even in simple mode)
    if len(all_audio_waveforms) > 0:
        out['audio_data'] = torch.stack(all_audio_waveforms)  # [N, audio_length]
    
    # Add audio scene graph if available (not in simple mode)
    if len(all_audio_objs) > 0:
        out['audio_objs'] = torch.cat(all_audio_objs)
        out['audio_attrs'] = torch.cat(all_audio_attrs)
        out['audio_triples'] = torch.cat(all_audio_triples)
        out['audio_obj_to_data'] = torch.cat(all_audio_obj_to_img)
        out['audio_triple_to_data'] = torch.cat(all_audio_triple_to_img)
    
    # Add multimodal unified GT if available
    if len(all_mm_objs) > 0:
        out['all_objs'] = torch.cat(all_mm_objs)
        out['all_attrs'] = torch.cat(all_mm_attrs)
        out['all_triples'] = torch.cat(all_mm_triples)
        out['all_obj_to_data'] = torch.cat(all_mm_obj_to_img)
        out['all_triple_to_data'] = torch.cat(all_mm_triple_to_img)
    
    return out


def vg_uncollate_fn(batch):
    """
    Inverse operation to the above.
    """
    imgs, objs, boxes, triples, obj_to_img, triple_to_img = batch
    out = []
    obj_offset = 0
    for i in range(imgs.size(0)):
        cur_img = imgs[i]
        o_idxs = (obj_to_img == i).nonzero().view(-1)
        t_idxs = (triple_to_img == i).nonzero().view(-1)
        cur_objs = objs[o_idxs]
        cur_boxes = boxes[o_idxs]
        cur_triples = triples[t_idxs].clone()
        cur_triples[:, 0] -= obj_offset
        cur_triples[:, 2] -= obj_offset
        obj_offset += cur_objs.size(0)
        out.append((cur_img, cur_objs, cur_boxes, cur_triples))
    return out


def build_vg_dsets(args):
    with open(args.vocab_json, 'r') as f:
        vocab = json.load(f)
    dset_kwargs = {
        'vocab': vocab,
        'h5_path': args.train_h5 if args.train_h5 else args.val_h5,  # Use val_h5 if train_h5 is None
        'image_dir': args.vg_image_dir,
        'image_size': args.image_size,
        'max_samples': args.num_train_samples,
        'text_h5_path': args.train_text_h5 if hasattr(args, 'train_text_h5') else None,
        'audio_h5_path': args.train_audio_h5 if hasattr(args, 'train_audio_h5') else None,
        'audio_dir': args.audio_dir if hasattr(args, 'audio_dir') else None,
        'audio_sample_rate': args.audio_sample_rate if hasattr(args, 'audio_sample_rate') else 16000,
        'max_audio_length': args.max_audio_length if hasattr(args, 'max_audio_length') else 10.0,
        'mm_jsonl_path': args.train_mm_jsonl if hasattr(args, 'train_mm_jsonl') else None,
        'simple_mode': args.simple_mode if hasattr(args, 'simple_mode') else False,
    }
    
    # Only create train dataset if train_h5 is provided
    if args.train_h5 is not None:
        train_dset = VgMultimodalDataset(**dset_kwargs)
        iter_per_epoch = len(train_dset) // args.batch_size
        print('There are %d iterations per epoch' % iter_per_epoch)
    else:
        train_dset = None
        print('Skipping training dataset (train_h5 is None)')

    dset_kwargs['h5_path'] = args.val_h5
    if hasattr(args, 'val_text_h5'):
        dset_kwargs['text_h5_path'] = args.val_text_h5
    if hasattr(args, 'val_audio_h5'):
        dset_kwargs['audio_h5_path'] = args.val_audio_h5
    if hasattr(args, 'val_mm_jsonl'):
        dset_kwargs['mm_jsonl_path'] = args.val_mm_jsonl
    del dset_kwargs['max_samples']
    val_dset = VgMultimodalDataset(**dset_kwargs)
    
    return vocab, train_dset, val_dset


def build_loaders(args):
    if args.dataset == 'vg':
        vocab, train_dset, val_dset = build_vg_dsets(args)
        collate_fn = vg_collate_fn

    loader_kwargs = {
        'batch_size': args.batch_size,
        'num_workers': args.loader_num_workers,
        'shuffle': True,
        'collate_fn': collate_fn,
    }
    
    # Only create train loader if train_dset has samples
    train_loader = None
    if train_dset is not None and len(train_dset) > 0:
        train_loader = DataLoader(train_dset, **loader_kwargs)
    
    loader_kwargs['shuffle'] = args.shuffle_val
    val_loader = DataLoader(val_dset, **loader_kwargs)
    return vocab, train_loader, val_loader
