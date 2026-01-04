import torch
from typing import List, Dict, Any
import re

class RAGPipeline:
    """检索增强生成管道 - 完全离线版本"""
    
    def __init__(self, 
                 embedding_model,
                 vector_db):
        
        self.embedding_model = embedding_model
        self.vector_db = vector_db
        
        # 医疗知识库 - 预定义的回答
        self.medical_knowledge = {
            "高血压": {
                "症状": "高血压的常见症状包括：头痛、头晕、心悸、耳鸣、视力模糊、疲劳乏力等。",
                "原因": "高血压的原因包括：遗传因素、高盐饮食、肥胖、缺乏运动、过量饮酒、精神紧张、吸烟等。",
                "治疗": "高血压治疗包括生活方式干预（低盐饮食、适量运动、控制体重）和药物治疗（利尿剂、ACE抑制剂、钙通道阻滞剂等）。",
                "预防": "预防高血压的方法：定期测量血压、保持健康饮食、坚持运动、控制情绪、戒烟限酒。"
            },
            "糖尿病": {
                "症状": "糖尿病的症状包括：多饮、多尿、多食、体重下降、疲劳、视力模糊、伤口愈合缓慢等。",
                "原因": "糖尿病的主要原因是胰岛素分泌不足或胰岛素抵抗，与遗传、肥胖、不良生活方式有关。",
                "治疗": "糖尿病治疗包括：饮食控制、规律运动、口服降糖药、胰岛素治疗、定期监测血糖。",
                "预防": "预防糖尿病：控制体重、健康饮食、规律运动、定期检查血糖。"
            },
            "感冒": {
                "症状": "感冒症状：流鼻涕、打喷嚏、喉咙痛、咳嗽、发烧、头痛、全身乏力。",
                "原因": "感冒由病毒引起，主要通过飞沫传播。",
                "治疗": "感冒治疗：多休息、多喝水、服用感冒药、对症治疗。",
                "预防": "预防感冒：勤洗手、避免接触患者、增强免疫力。"
            },
            "心脏病": {
                "症状": "心脏病症状：胸痛、胸闷、心悸、呼吸困难、头晕、乏力。",
                "原因": "心脏病危险因素：高血压、高血脂、糖尿病、吸烟、肥胖、缺乏运动。",
                "治疗": "心脏病治疗：药物治疗、介入治疗、手术治疗、生活方式改变。",
                "预防": "预防心脏病：健康饮食、规律运动、控制血压血脂、戒烟限酒。"
            }
        }
        
        print("✅ RAG管道初始化完成（离线模式）")
    
    def retrieve_relevant_documents(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """检索相关文档"""
        try:
            query_embedding = self.embedding_model.embed_text(query)
            results = self.vector_db.search_similar(query_embedding, top_k=top_k)
            return results
        except Exception as e:
            print(f"检索失败: {e}")
            return []
    
    def format_context(self, documents: List[Dict[str, Any]]) -> str:
        """格式化检索到的文档为上下文"""
        if not documents:
            return "暂无相关医疗知识。"
        
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            source_name = doc["source"].split("/")[-1] if "/" in doc["source"] else doc["source"]
            text_preview = doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"]
            context_parts.append(f"[文档 {i} - {source_name}]:\n{text_preview}\n")
        
        return "\n".join(context_parts)
    
    def _match_question_type(self, query: str) -> Dict[str, Any]:
        """匹配问题类型"""
        query_lower = query.lower()
        
        # 检查疾病类型
        diseases = {
            "高血压": ["血压", "高血压", "高压"],
            "糖尿病": ["血糖", "糖尿病", "糖尿"],
            "感冒": ["感冒", "流感", "着凉"],
            "心脏病": ["心脏", "心病", "冠心病", "心肌"]
        }
        
        found_disease = None
        for disease, keywords in diseases.items():
            for keyword in keywords:
                if keyword in query_lower:
                    found_disease = disease
                    break
            if found_disease:
                break
        
        # 检查问题类型
        question_types = {
            "症状": ["症状", "表现", "有什么感觉", "什么现象", "什么感觉"],
            "原因": ["原因", "为什么", "怎么回事", "怎么会", "病因"],
            "治疗": ["治疗", "怎么治", "怎么办", "如何治疗", "怎么处理"],
            "预防": ["预防", "怎么防", "如何预防", "避免", "防范"]
        }
        
        found_type = None
        for q_type, keywords in question_types.items():
            for keyword in keywords:
                if keyword in query_lower:
                    found_type = q_type
                    break
            if found_type:
                break
        
        return {"disease": found_disease, "type": found_type}
    
    def generate_response(self, query: str, context: str) -> str:
        """基于查询和上下文生成回答"""
        # 分析问题
        analysis = self._match_question_type(query)
        disease = analysis["disease"]
        q_type = analysis["type"]
        
        # 构建回答
        response_parts = []
        
        # 如果有匹配的疾病和问题类型
        if disease and q_type:
            if disease in self.medical_knowledge and q_type in self.medical_knowledge[disease]:
                response_parts.append(self.medical_knowledge[disease][q_type])
            else:
                response_parts.append(f"关于{disease}的{q_type}信息：")
        
        # 如果有检索到的文档
        if context and "暂无相关医疗知识" not in context:
            response_parts.append("\n根据检索到的医疗知识：")
            response_parts.append(context[:500])  # 限制长度
        
        # 如果没有特定信息，提供通用回答
        if not response_parts:
            generic_responses = [
                "根据医疗知识库，建议您：\n1. 如有不适请及时就医\n2. 保持健康生活方式\n3. 遵医嘱进行治疗",
                "医疗建议：定期体检、健康饮食、适量运动、充足睡眠。",
                "如遇医疗问题，请咨询专业医生获取准确诊断。",
                "健康小贴士：注意个人卫生，均衡营养，保持良好心态。"
            ]
            import random
            response_parts.append(random.choice(generic_responses))
        
        # 添加免责声明
        response_parts.append("\n\n---\n*注：本回答基于医疗知识库生成，仅供参考，不能替代专业医疗建议。如有需要请咨询医生。*")
        
        return "\n".join(response_parts)
    
    def _clean_response(self, response: str) -> str:
        """清理生成的响应"""
        # 移除重复行
        lines = response.split('\n')
        seen = set()
        unique_lines = []
        
        for line in lines:
            line_stripped = line.strip()
            if line_stripped and line_stripped not in seen:
                seen.add(line_stripped)
                unique_lines.append(line)
        
        response = '\n'.join(unique_lines)
        
        # 截断到合适的长度
        if len(response) > 1000:
            response = response[:1000] + "..."
        
        return response
    
    def query(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """完整RAG查询流程"""
        # 检索相关文档
        retrieved_docs = self.retrieve_relevant_documents(question, top_k=top_k)
        
        # 格式化上下文
        context = self.format_context(retrieved_docs)
        
        # 生成回答
        response = self.generate_response(question, context)
        
        return {
            "question": question,
            "retrieved_documents": retrieved_docs,
            "context": context,
            "response": response
        }