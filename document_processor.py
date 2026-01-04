import re
import json
import pandas as pd
from typing import List, Dict, Any
from bs4 import BeautifulSoup
import markdown

class DocumentProcessor:
    """处理HTML、Markdown、JSON和Parquet文档，进行清洗和分块"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # 中文文本分割符，按优先级排序
        self.separators = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    
    def clean_html(self, html_content: str) -> str:
        """清理HTML标签，提取文本内容"""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # 移除脚本和样式标签
        for script in soup(["script", "style"]):
            script.decompose()
        
        # 获取文本
        text = soup.get_text()
        
        # 清理多余的空格和换行
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return text
    
    def clean_markdown(self, markdown_content: str) -> str:
        """将Markdown转换为纯文本"""
        html_content = markdown.markdown(markdown_content)
        return self.clean_html(html_content)
    
    def split_text(self, text: str) -> List[str]:
        """将文本分割成块（不使用LangChain）"""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            # 计算当前块的结束位置
            end = start + self.chunk_size
            
            # 如果还没到文本末尾
            if end < len(text):
                # 尝试在分割符处断开
                found_separator = False
                for separator in self.separators:
                    if separator:
                        # 从结束位置向前找分割符
                        separator_pos = text.rfind(separator, start, end)
                        if separator_pos != -1 and separator_pos > start:
                            end = separator_pos + len(separator)
                            found_separator = True
                            break
                
                # 如果没有找到合适的分割符，就在结束位置断开
                if not found_separator:
                    # 尝试向后找第一个分割符
                    for separator in self.separators:
                        if separator:
                            separator_pos = text.find(separator, end)
                            if separator_pos != -1:
                                end = separator_pos + len(separator)
                                break
            
            # 提取当前块
            chunk = text[start:end].strip()
            if chunk:  # 只添加非空块
                chunks.append(chunk)
            
            # 更新起始位置，考虑重叠
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
        
        return chunks
    
    def create_chunks_with_metadata(self, text: str, source: str) -> List[Dict[str, Any]]:
        """创建带有元数据的文本块"""
        chunks = self.split_text(text)
        
        chunks_with_metadata = []
        for i, chunk in enumerate(chunks):
            chunks_with_metadata.append({
                "text": chunk,
                "source": source,
                "chunk_id": i,
                "length": len(chunk)
            })
        
        return chunks_with_metadata
    
    def process_html_file(self, file_path: str) -> List[Dict[str, Any]]:
        """处理HTML文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            cleaned_text = self.clean_html(html_content)
            chunks = self.create_chunks_with_metadata(cleaned_text, file_path)
            
            print(f"成功处理HTML文件: {file_path}, 生成 {len(chunks)} 个文本块")
            return chunks
        except Exception as e:
            print(f"处理HTML文件失败 {file_path}: {e}")
            return []
    
    def process_markdown_file(self, file_path: str) -> List[Dict[str, Any]]:
        """处理Markdown文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                markdown_content = f.read()
            
            cleaned_text = self.clean_markdown(markdown_content)
            chunks = self.create_chunks_with_metadata(cleaned_text, file_path)
            
            print(f"成功处理Markdown文件: {file_path}, 生成 {len(chunks)} 个文本块")
            return chunks
        except Exception as e:
            print(f"处理Markdown文件失败 {file_path}: {e}")
            return []
    
    def process_json_file(self, file_path: str) -> List[Dict[str, Any]]:
        """处理JSON文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 根据JSON结构提取文本
            texts = []
            
            if isinstance(data, dict):
                # 如果是字典，提取所有文本字段
                for key, value in data.items():
                    if isinstance(value, str):
                        texts.append(f"{key}: {value}")
                    elif isinstance(value, (list, dict)):
                        # 将复杂结构转换为字符串
                        texts.append(f"{key}: {json.dumps(value, ensure_ascii=False)}")
                    else:
                        texts.append(f"{key}: {str(value)}")
            
            elif isinstance(data, list):
                # 如果是列表，遍历每个元素
                for i, item in enumerate(data):
                    if isinstance(item, dict):
                        text_parts = []
                        for k, v in item.items():
                            if isinstance(v, str):
                                text_parts.append(f"{k}: {v}")
                            elif isinstance(v, (list, dict)):
                                text_parts.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
                            else:
                                text_parts.append(f"{k}: {str(v)}")
                        if text_parts:
                            texts.append(f"条目{i+1}: {' | '.join(text_parts)}")
                    elif isinstance(item, str):
                        texts.append(f"条目{i+1}: {item}")
                    else:
                        texts.append(f"条目{i+1}: {json.dumps(item, ensure_ascii=False)}")
            
            # 合并所有文本
            combined_text = "\n".join(texts)
            
            if not combined_text.strip():
                print(f"警告: JSON文件 {file_path} 没有提取到文本内容")
                return []
            
            # 分割成块
            chunks = self.create_chunks_with_metadata(combined_text, file_path)
            
            print(f"成功处理JSON文件: {file_path}, 生成 {len(chunks)} 个文本块")
            return chunks
            
        except Exception as e:
            print(f"处理JSON文件失败 {file_path}: {e}")
            import traceback
            print(traceback.format_exc())
            return []
    
    def process_parquet_file(self, file_path: str) -> List[Dict[str, Any]]:
        """处理Parquet文件"""
        try:
            # 读取Parquet文件
            df = pd.read_parquet(file_path)
            
            print(f"读取Parquet文件成功: {file_path}, 形状: {df.shape}")
            
            # 将DataFrame转换为文本
            texts = []
            
            # 遍历每一行
            for idx, row in df.iterrows():
                row_texts = []
                for column in df.columns:
                    value = row[column]
                    if pd.notna(value):  # 只处理非空值
                        if isinstance(value, str):
                            row_texts.append(f"{column}: {value}")
                        else:
                            row_texts.append(f"{column}: {str(value)}")
                
                if row_texts:
                    texts.append(f"行{idx+1}: {' | '.join(row_texts)}")
            
            # 合并所有文本
            combined_text = "\n".join(texts)
            
            if not combined_text.strip():
                print(f"警告: Parquet文件 {file_path} 没有提取到文本内容")
                return []
            
            # 分割成块
            chunks = self.create_chunks_with_metadata(combined_text, file_path)
            
            print(f"成功处理Parquet文件: {file_path}, 生成 {len(chunks)} 个文本块")
            return chunks
            
        except Exception as e:
            print(f"处理Parquet文件失败 {file_path}: {e}")
            import traceback
            print(traceback.format_exc())
            return []
    
    def process_text_file(self, file_path: str) -> List[Dict[str, Any]]:
        """处理纯文本文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            chunks = self.create_chunks_with_metadata(text, file_path)
            
            print(f"成功处理文本文件: {file_path}, 生成 {len(chunks)} 个文本块")
            return chunks
        except Exception as e:
            print(f"处理文本文件失败 {file_path}: {e}")
            return []
    
    def process_file(self, file_path: str) -> List[Dict[str, Any]]:
        """根据文件扩展名自动选择处理方法"""
        if file_path.endswith(('.html', '.htm')):
            return self.process_html_file(file_path)
        elif file_path.endswith('.md'):
            return self.process_markdown_file(file_path)
        elif file_path.endswith('.json'):
            return self.process_json_file(file_path)
        elif file_path.endswith('.parquet'):
            return self.process_parquet_file(file_path)
        else:
            # 默认为文本文件
            return self.process_text_file(file_path)