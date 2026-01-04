import numpy as np
import hashlib
import json
from typing import List
import os

class EmbeddingModel:
    """完全离线的嵌入模型 - 不需要网络连接"""
    
    def __init__(self, dimension=256):
        self.dimension = dimension
        self.word_vectors = {}
        self._build_vocab()
        print(f"✅ 离线嵌入模型初始化完成，维度: {dimension}")
    
    def _build_vocab(self):
        """构建基础词汇表"""
        # 常见中文词汇
        common_words = [
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去',
            '你', '会', '着', '没有', '看', '好', '自己', '这', '那', '里', '来', '把', '还', '用', '想', '做', '种', '吃', '走', '睡',
            '病', '医', '药', '医院', '医生', '病人', '治疗', '疾病', '健康', '身体', '症状', '诊断', '预防', '高血压', '糖尿病', '感冒',
            '发烧', '头痛', '咳嗽', '血压', '血糖', '心脏', '肺', '肝', '肾', '胃', '肠', '脑', '血', '疼痛', '检查', '手术', '药物',
            '中药', '西药', '处方', '疫苗', '感染', '病毒', '细菌', '炎症', '肿瘤', '癌症', '康复', '护理', '营养', '饮食', '运动',
            '休息', '睡眠', '心理', '精神', '压力', '焦虑', '抑郁'
        ]
        
        # 为每个词生成向量
        for word in common_words:
            # 使用hash生成确定性的向量
            seed = int(hashlib.md5(word.encode('utf-8')).hexdigest(), 16) % (2**32)
            np.random.seed(seed)
            self.word_vectors[word] = np.random.randn(self.dimension).astype(np.float32)
            # 归一化
            norm = np.linalg.norm(self.word_vectors[word])
            if norm > 0:
                self.word_vectors[word] = self.word_vectors[word] / norm
    
    def embed_text(self, text: str) -> np.ndarray:
        """生成文本嵌入"""
        if not text or len(text.strip()) == 0:
            return np.zeros(self.dimension)
        
        # 分割文本为词汇
        words = []
        for char in text:
            if char.strip():  # 非空字符
                words.append(char)
        
        # 添加一些常见的双字词
        for i in range(len(text) - 1):
            two_char = text[i:i+2]
            if two_char in self.word_vectors:
                words.append(two_char)
        
        # 如果没有匹配到词汇，使用整个文本的hash
        if not words:
            seed = int(hashlib.md5(text.encode('utf-8')).hexdigest(), 16) % (2**32)
            np.random.seed(seed)
            embedding = np.random.randn(self.dimension).astype(np.float32)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            return embedding
        
        # 计算所有词汇向量的平均值
        vectors = []
        for word in words:
            if word in self.word_vectors:
                vectors.append(self.word_vectors[word])
            else:
                # 为未知词生成向量
                seed = int(hashlib.md5(word.encode('utf-8')).hexdigest(), 16) % (2**32)
                np.random.seed(seed)
                vec = np.random.randn(self.dimension).astype(np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                vectors.append(vec)
        
        if not vectors:
            return np.zeros(self.dimension)
        
        # 平均所有向量
        embedding = np.mean(vectors, axis=0)
        
        # 归一化
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """批量生成嵌入"""
        return [self.embed_text(text) for text in texts]
    
    def get_embedding_dimension(self) -> int:
        return self.dimension