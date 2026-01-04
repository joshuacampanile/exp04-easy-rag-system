import os
from dataclasses import dataclass

@dataclass
class Config:
    # 模型配置 - 完全离线，不需要模型名称
    EMBEDDING_MODEL_NAME = "offline"
    # 移除 GENERATION_MODEL_NAME
    
    # 向量数据库配置
    VECTOR_DIMENSION = 256  # 离线模型的维度
    COLLECTION_NAME = "medical_knowledge"
    
    # 文本处理配置
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # 检索配置
    TOP_K_RESULTS = 3
    
    # 路径配置
    KNOWLEDGE_BASE_DIR = "medical_knowledge"
    PERSIST_DIRECTORY = "./vector_store"
    
    # Streamlit配置
    PAGE_TITLE = "医疗检索增强生成系统"
    PAGE_ICON = "🏥"

config = Config()