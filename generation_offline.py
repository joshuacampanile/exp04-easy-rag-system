import random
from typing import Dict, Any

class OfflineGenerator:
    """离线的文本生成器"""
    
    def __init__(self):
        self.medical_responses = {
            "高血压": [
                "高血压是一种常见的心血管疾病，主要特征是动脉血压持续升高。",
                "高血压的常见症状包括头痛、头晕、心悸等，需要定期监测血压。",
                "治疗高血压包括药物治疗和生活方式干预，如低盐饮食和适量运动。"
            ],
            "糖尿病": [
                "糖尿病是一种代谢性疾病，特征是血糖水平持续升高。",
                "糖尿病患者需要控制饮食，定期监测血糖，并按医嘱使用药物。",
                "预防糖尿病的关键是健康饮食、规律运动和维持正常体重。"
            ],
            "感冒": [
                "感冒是由病毒引起的呼吸道感染，症状包括流鼻涕、咳嗽、喉咙痛。",
                "感冒通常在一周内自愈，多休息、多喝水有助于恢复。",
                "预防感冒要注意个人卫生，勤洗手，避免接触感染者。"
            ],
            "心脏病": [
                "心脏病包括多种类型，如冠心病、心肌梗死等，需要及时诊治。",
                "心脏病的危险因素包括高血压、高血脂、吸烟和不健康饮食。",
                "保持健康生活方式可以降低心脏病风险，如戒烟、健康饮食和规律运动。"
            ]
        }
        
        self.general_responses = [
            "根据医疗知识，建议您咨询专业医生获取准确诊断和治疗方案。",
            "保持健康的生活方式，包括均衡饮食、适量运动和充足睡眠。",
            "如有不适，请及时就医，不要自行用药。",
            "定期体检有助于早期发现健康问题。"
        ]
    
    def generate_response(self, query: str, context: str = "") -> str:
        """生成回答"""
        # 简单的关键词匹配
        query_lower = query.lower()
        
        # 检查是否有特定疾病
        for disease in self.medical_responses:
            if disease in query:
                responses = self.medical_responses[disease]
                return random.choice(responses)
        
        # 如果有上下文，提取关键信息
        if context:
            # 简单的上下文处理
            if "血压" in context:
                return "根据相关信息，建议您关注血压控制，保持健康生活方式。"
            elif "血糖" in context:
                return "根据相关信息，血糖管理很重要，建议定期监测并遵循医嘱。"
            elif "症状" in context:
                return "症状是疾病的重要表现，如有持续症状请及时就医。"
        
        # 通用回答
        return random.choice(self.general_responses)