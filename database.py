import os
import json
import numpy as np
from typing import List, Dict, Any
import time

class VectorDatabase:
    """简化的向量数据库（使用文件存储）"""
    
    def __init__(self, collection_name: str = "medical_knowledge", persist_dir: str = "./vector_store"):
        self.collection_name = collection_name
        self.persist_dir = persist_dir
        self.data_file = os.path.join(persist_dir, f"{collection_name}.json")
        self.embeddings_file = os.path.join(persist_dir, f"{collection_name}_embeddings.npy")
        
        # 确保目录存在
        os.makedirs(persist_dir, exist_ok=True)
        
        # 加载现有数据
        self.documents = []
        self.embeddings = []
        self._load_data()
        
        print(f"简化向量数据库初始化完成，当前有 {len(self.documents)} 个文档")
    
    def _load_data(self):
        """加载数据"""
        try:
            if os.path.exists(self.data_file):
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    self.documents = json.load(f)
                print(f"从 {self.data_file} 加载了 {len(self.documents)} 个文档")
            
            if os.path.exists(self.embeddings_file):
                self.embeddings = np.load(self.embeddings_file, allow_pickle=True).tolist()
        except Exception as e:
            print(f"加载数据失败: {e}")
            self.documents = []
            self.embeddings = []
    
    def _save_data(self):
        """保存数据"""
        try:
            with open(self.data_file, 'w', encoding='utf-8') as f:
                json.dump(self.documents, f, ensure_ascii=False, indent=2)
            
            if self.embeddings:
                np.save(self.embeddings_file, np.array(self.embeddings))
        except Exception as e:
            print(f"保存数据失败: {e}")
    
    def create_collection(self, dimension: int):
        """创建集合（兼容性方法）"""
        print(f"创建集合 '{self.collection_name}'，向量维度: {dimension}")
        return True
    
    def insert_documents(self, documents: List[Dict[str, Any]], embeddings: List[np.ndarray]):
        """插入文档"""
        if not documents:
            print("没有文档可插入")
            return
        
        for i, doc in enumerate(documents):
            doc_data = {
                "id": f"doc_{int(time.time())}_{i}",
                "text": doc.get("text", ""),
                "source": doc.get("source", "unknown"),
                "chunk_id": doc.get("chunk_id", i),
                "timestamp": time.time()
            }
            self.documents.append(doc_data)
        
        if embeddings:
            self.embeddings.extend([emb.tolist() for emb in embeddings])
        
        # 保存到文件
        self._save_data()
        
        print(f"成功插入 {len(documents)} 个文档")
        return {"insert_count": len(documents)}
    
    def search_similar(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        """搜索相似文档（简单的余弦相似度计算）"""
        if not self.documents or not self.embeddings:
            print("数据库为空，返回空结果")
            return []
        
        query_vec = query_embedding.flatten()
        similarities = []
        
        # 计算相似度
        for i, emb in enumerate(self.embeddings):
            doc_vec = np.array(emb).flatten()
            if len(doc_vec) == len(query_vec):
                # 计算余弦相似度
                similarity = np.dot(query_vec, doc_vec) / (
                    np.linalg.norm(query_vec) * np.linalg.norm(doc_vec)
                )
                similarities.append((i, similarity))
        
        # 按相似度排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # 返回前top_k个结果
        results = []
        for i, (doc_idx, score) in enumerate(similarities[:top_k]):
            if doc_idx < len(self.documents):
                doc = self.documents[doc_idx]
                results.append({
                    "text": doc.get("text", ""),
                    "source": doc.get("source", "unknown"),
                    "chunk_id": doc.get("chunk_id", 0),
                    "score": float(score)
                })
        
        print(f"搜索完成，返回 {len(results)} 个结果")
        return results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "row_count": len(self.documents),
            "database_type": "SimpleFileDB",
            "collection_name": self.collection_name,
            "embedding_count": len(self.embeddings)
        }
    
    def clear_collection(self):
        """清空集合"""
        self.documents = []
        self.embeddings = []
        
        # 删除文件
        try:
            if os.path.exists(self.data_file):
                os.remove(self.data_file)
            if os.path.exists(self.embeddings_file):
                os.remove(self.embeddings_file)
        except:
            pass
        
        print(f"集合 '{self.collection_name}' 已清空")
    
    def close(self):
        """关闭连接"""
        self._save_data()
        print("数据库连接已关闭")


# ====== 测试函数 ======
def test_vector_database():
    """测试向量数据库功能"""
    print("=" * 50)
    print("开始测试向量数据库...")
    
    # 1. 创建数据库实例
    print("\n1. 创建数据库实例...")
    db = VectorDatabase(collection_name="test_medical", persist_dir="./test_vector_store")
    
    # 2. 创建集合
    print("\n2. 创建集合...")
    db.create_collection(dimension=384)  # 假设使用384维向量
    
    # 3. 准备测试数据和嵌入向量
    print("\n3. 准备测试数据...")
    test_documents = [
        {
            "text": "高血压是一种常见的心血管疾病，主要特征是动脉血压持续升高。",
            "source": "medical_textbook",
            "chunk_id": 1
        },
        {
            "text": "糖尿病是由于胰岛素分泌不足或作用障碍引起的慢性代谢性疾病。",
            "source": "medical_textbook", 
            "chunk_id": 2
        },
        {
            "text": "感冒是由病毒引起的上呼吸道感染，常见症状包括咳嗽、流鼻涕和发烧。",
            "source": "medical_handbook",
            "chunk_id": 3
        }
    ]
    
    # 创建一些随机的测试嵌入向量（384维）
    np.random.seed(42)  # 固定随机种子以便复现
    test_embeddings = []
    for i in range(3):
        # 创建归一化的随机向量
        embedding = np.random.randn(384)
        embedding = embedding / np.linalg.norm(embedding)  # 归一化
        test_embeddings.append(embedding)
    
    # 4. 插入文档
    print("\n4. 插入文档...")
    result = db.insert_documents(test_documents, test_embeddings)
    print(f"插入结果: {result}")
    
    # 5. 获取统计信息
    print("\n5. 获取统计信息...")
    stats = db.get_collection_stats()
    print(f"数据库统计: {stats}")
    
    # 6. 测试搜索
    print("\n6. 测试相似度搜索...")
    
    # 创建一个查询向量（与第一个文档相似）
    query_embedding = test_embeddings[0] + np.random.randn(384) * 0.1  # 添加一些噪声
    query_embedding = query_embedding / np.linalg.norm(query_embedding)  # 重新归一化
    
    search_results = db.search_similar(query_embedding, top_k=2)
    print(f"搜索到 {len(search_results)} 个结果:")
    for i, result in enumerate(search_results):
        print(f"\n结果 {i+1}:")
        print(f"  文本: {result['text'][:60]}...")
        print(f"  来源: {result['source']}")
        print(f"  相似度分数: {result['score']:.4f}")
    
    # 7. 测试清空功能
    print("\n7. 测试清空集合...")
    db.clear_collection()
    
    # 8. 再次获取统计信息
    print("\n8. 清空后统计信息...")
    stats_after = db.get_collection_stats()
    print(f"清空后数据库统计: {stats_after}")
    
    # 9. 关闭数据库
    print("\n9. 关闭数据库...")
    db.close()
    
    print("\n" + "=" * 50)
    print("测试完成！")
    
    # 清理测试目录
    import shutil
    if os.path.exists("./test_vector_store"):
        shutil.rmtree("./test_vector_store")
        print("已清理测试目录")


# 如果是直接运行这个文件，则执行测试
if __name__ == "__main__":
    test_vector_database()