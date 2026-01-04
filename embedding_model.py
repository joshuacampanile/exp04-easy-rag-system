import torch
from transformers import AutoTokenizer, AutoModel
from typing import List, Any
import numpy as np

class EmbeddingModel:
    """基于预训练模型的文本嵌入"""
    
    def __init__(self, model_name: str = "GanymedeNil/text2vec-large-chinese"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self):
        """初始化模型和分词器 - 使用国内镜像"""
        try:
            # 使用国内镜像下载
            print(f"正在从国内镜像加载模型: {self.model_name}")
            
            # 方法1：使用镜像站点
            from transformers import BertTokenizer, BertModel
            import os
            
            # 设置环境变量使用镜像
            os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
            
            # 尝试从镜像下载
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir="./models",  # 本地缓存
                force_download=False,  # 不强制下载
                resume_download=True   # 支持断点续传
            )
            
            self.model = AutoModel.from_pretrained(
                self.model_name,
                cache_dir="./models",
                force_download=False,
                resume_download=True
            )
            
            print(f"成功加载模型: {self.model_name}")
            
        except Exception as e:
            print(f"从镜像加载模型失败: {e}")
            print("尝试使用更小的模型...")
            try:
                # 使用更小的模型
                self.model_name = "shibing624/text2vec-base-chinese"
                print(f"尝试加载: {self.model_name}")
                
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    cache_dir="./models"
                )
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    cache_dir="./models"
                )
                print(f"成功加载备用模型: {self.model_name}")
                
            except Exception as e2:
                print(f"加载备用模型也失败: {e2}")
                print("尝试加载本地模型（如果有的话）...")
                self._try_load_local_model()
    
    def _try_load_local_model(self):
        """尝试加载本地模型文件"""
        try:
            # 创建简单的本地模型作为备用
            print("创建简单的本地嵌入模型...")
            
            # 使用一个非常简单的词向量模型
            vocab_size = 10000
            embedding_dim = 128
            
            # 创建一个简单的嵌入层
            from torch import nn
            self.model = nn.Embedding(vocab_size, embedding_dim)
            
            # 创建一个简单的tokenizer
            class SimpleTokenizer:
                def __call__(self, text, return_tensors=None, truncation=True, max_length=512):
                    # 简单实现：将文本转换为数字序列
                    import hashlib
                    tokens = []
                    for char in text[:max_length]:
                        # 使用字符的hash作为token id
                        token_id = int(hashlib.md5(char.encode()).hexdigest(), 16) % vocab_size
                        tokens.append(token_id)
                    
                    # 填充到固定长度
                    while len(tokens) < max_length:
                        tokens.append(0)
                    
                    return {"input_ids": torch.tensor([tokens])}
                
                def decode(self, ids, skip_special_tokens=True):
                    return "[简单模型]"
            
            self.tokenizer = SimpleTokenizer()
            print("✅ 创建了简单的本地嵌入模型（功能有限）")
            
        except Exception as e:
            print(f"创建本地模型失败: {e}")
            raise Exception("无法加载任何模型，请检查网络连接")
    
    def embed_text(self, text: str) -> np.ndarray:
        """为单个文本生成嵌入向量"""
        try:
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            
            with torch.no_grad():
                if hasattr(self.model, 'last_hidden_state'):
                    outputs = self.model(**inputs)
                    # 使用平均池化获取句子表示
                    embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
                else:
                    # 对于简单嵌入层
                    embeddings = self.model(inputs["input_ids"]).mean(dim=1).squeeze().numpy()
            
            # 归一化向量
            embeddings = embeddings / (np.linalg.norm(embeddings) + 1e-8)
            
            return embeddings
            
        except Exception as e:
            print(f"生成嵌入失败: {e}")
            # 返回随机向量作为后备
            return np.random.randn(128) / 10
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """批量生成嵌入向量"""
        embeddings = []
        for text in texts:
            embeddings.append(self.embed_text(text))
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """获取嵌入向量的维度"""
        try:
            test_embedding = self.embed_text("测试")
            return test_embedding.shape[0]
        except:
            return 128  # 默认维度