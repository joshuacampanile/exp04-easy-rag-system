import streamlit as st
import os
import sys
import pandas as pd
from pathlib import Path
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from document_processor import DocumentProcessor
from embedding_model import EmbeddingModel
from database import VectorDatabase
from rag_pipeline import RAGPipeline

st.set_page_config(
    page_title=Config.PAGE_TITLE,
    page_icon=Config.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏥 医疗检索增强生成系统")
st.markdown("### Medical Retrieval-Augmented Generation System")

if 'initialized' not in st.session_state:
    st.session_state.initialized = False
if 'vector_db' not in st.session_state:
    st.session_state.vector_db = None
if 'embedding_model' not in st.session_state:
    st.session_state.embedding_model = None
if 'rag_pipeline' not in st.session_state:
    st.session_state.rag_pipeline = None
if 'knowledge_loaded' not in st.session_state:
    st.session_state.knowledge_loaded = False
if 'query_history' not in st.session_state:
    st.session_state.query_history = []

with st.sidebar:
    st.header("系统配置")
    
    st.subheader("模型设置")
    embedding_model_name = st.selectbox(
        "嵌入模型",
        ["GanymedeNil/text2vec-large-chinese", "shibing624/text2vec-base-chinese"],
        index=0
    )
    
    generation_model_name = st.selectbox(
        "生成模型",
        ["uer/gpt2-chinese-cluecorpussmall", "distilgpt2"],
        index=0
    )
    
    st.subheader("检索设置")
    top_k = st.slider("检索文档数量", 1, 10, 3)
    chunk_size = st.slider("文本分块大小", 100, 1000, 500)
    chunk_overlap = st.slider("分块重叠大小", 0, 200, 50)
    
    st.subheader("系统操作")
    col1, col2 = st.columns(2)
    
    with col1:
        initialize_btn = st.button("初始化系统", type="primary", use_container_width=True)
    
    with col2:
        clear_btn = st.button("清空数据库", type="secondary", use_container_width=True)
    
    st.subheader("知识库管理")
    knowledge_files = st.file_uploader(
    "上传医疗知识文档",
    type=['html', 'htm', 'md', 'txt', 'json', 'parquet'],
    accept_multiple_files=True,
    help="支持HTML、Markdown、文本、JSON和Parquet格式"
)
    
    load_knowledge_btn = st.button("加载知识库", type="primary", use_container_width=True)
    
    st.subheader("系统状态")
    if st.session_state.initialized:
        st.success("✅ 系统已初始化")
    else:
        st.warning("⚠️ 系统未初始化")
    
    if st.session_state.knowledge_loaded and st.session_state.vector_db:
        try:
            stats = st.session_state.vector_db.get_collection_stats()
            if 'row_count' in stats:
                st.info(f"📊 知识库文档数: {stats['row_count']}")
        except:
            pass

def initialize_system():
    try:
        with st.spinner("正在初始化系统组件..."):
            # 初始化嵌入模型
            st.session_state.embedding_model = EmbeddingModel()
            
            # 初始化向量数据库
            st.session_state.vector_db = VectorDatabase(
                collection_name=Config.COLLECTION_NAME,
                persist_dir=Config.PERSIST_DIRECTORY
            )
            
            # 获取嵌入维度并创建集合
            dimension = st.session_state.embedding_model.get_embedding_dimension()
            st.session_state.vector_db.create_collection(dimension)
            
            # 初始化RAG管道（完全离线版本）
            st.session_state.rag_pipeline = RAGPipeline(
                embedding_model=st.session_state.embedding_model,
                vector_db=st.session_state.vector_db
            )
            
            st.session_state.initialized = True
            st.success("✅ 系统初始化成功！")
            
    except Exception as e:
        st.error(f"❌ 系统初始化失败: {str(e)}")
        import traceback
        st.error("详细错误信息:")
        st.code(traceback.format_exc())
def load_knowledge_base():
    if not st.session_state.initialized:
        st.warning("请先初始化系统")
        return
    
    try:
        if knowledge_files:
            documents = []
            with st.spinner("正在处理上传的文档..."):
                processor = DocumentProcessor(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )
                
                for uploaded_file in knowledge_files:
                    file_path = os.path.join(Config.KNOWLEDGE_BASE_DIR, uploaded_file.name)
                    
                    # 保存上传的文件
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    st.info(f"处理文件: {uploaded_file.name}")
                    
                    # 根据文件类型选择处理方法
                    if uploaded_file.name.endswith(('.html', '.htm')):
                        file_chunks = processor.process_html_file(file_path)
                    elif uploaded_file.name.endswith('.md'):
                        file_chunks = processor.process_markdown_file(file_path)
                    elif uploaded_file.name.endswith('.json'):
                        file_chunks = processor.process_json_file(file_path)
                    elif uploaded_file.name.endswith('.parquet'):
                        file_chunks = processor.process_parquet_file(file_path)
                    else:
                        # 默认为文本文件
                        file_chunks = processor.process_text_file(file_path)
                    
                    if file_chunks:
                        documents.extend(file_chunks)
                        st.success(f"✓ {uploaded_file.name}: 提取了 {len(file_chunks)} 个文本块")
                    else:
                        st.warning(f"⚠ {uploaded_file.name}: 未能提取文本内容")
            
            if documents:
                with st.spinner("正在生成文本嵌入..."):
                    texts = [doc["text"] for doc in documents]
                    embeddings = st.session_state.embedding_model.embed_batch(texts)
                
                with st.spinner("正在存储到向量数据库..."):
                    result = st.session_state.vector_db.insert_documents(documents, embeddings)
                
                if result:
                    st.session_state.knowledge_loaded = True
                    st.success(f"✅ 成功加载 {len(documents)} 个文本块到知识库！")
                    
                    # 显示加载的文件统计
                    file_stats = {}
                    for doc in documents:
                        source = doc["source"]
                        file_stats[source] = file_stats.get(source, 0) + 1
                    
                    st.info("📊 文件统计:")
                    for file_path, count in file_stats.items():
                        file_name = file_path.split("/")[-1]
                        st.info(f"  - {file_name}: {count} 个文本块")
                else:
                    st.error("❌ 存储到向量数据库失败")
            else:
                st.warning("⚠ 没有提取到任何文本内容，请检查文件格式")
                
        else:
            # 自动加载项目中的医疗文件
            with st.spinner("正在搜索并加载医疗知识文件..."):
                processor = DocumentProcessor(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )
                
                documents = []
                loaded_files = []
                
                # 搜索当前目录下的医疗相关文件
                current_dir = Path(".")
                
                # 定义医疗相关的文件模式
                medical_patterns = [
                    "medical*.json",
                    "medical*.parquet",
                    "*medical*.json", 
                    "*medical*.parquet",
                    "*disease*.json",
                    "*disease*.parquet",
                    "*health*.json",
                    "*health*.parquet"
                ]
                
                # 搜索并加载文件
                for pattern in medical_patterns:
                    for file_path in current_dir.glob(pattern):
                        if file_path.name not in loaded_files:
                            st.info(f"🔍 发现文件: {file_path.name}")
                            loaded_files.append(file_path.name)
                            
                            if file_path.suffix.lower() == '.json':
                                file_chunks = processor.process_json_file(str(file_path))
                            elif file_path.suffix.lower() == '.parquet':
                                file_chunks = processor.process_parquet_file(str(file_path))
                            else:
                                continue
                            
                            if file_chunks:
                                documents.extend(file_chunks)
                                st.success(f"✓ {file_path.name}: 加载了 {len(file_chunks)} 个文本块")
                
                # 加载HTML医疗知识（如果存在）
                knowledge_dir = Path(Config.KNOWLEDGE_BASE_DIR)
                if knowledge_dir.exists():
                    for file_path in knowledge_dir.glob("*.html"):
                        if file_path.name not in loaded_files:
                            st.info(f"🔍 发现HTML文件: {file_path.name}")
                            loaded_files.append(file_path.name)
                            file_chunks = processor.process_html_file(str(file_path))
                            if file_chunks:
                                documents.extend(file_chunks)
                                st.success(f"✓ {file_path.name}: 加载了 {len(file_chunks)} 个文本块")
                    
                    for file_path in knowledge_dir.glob("*.md"):
                        if file_path.name not in loaded_files:
                            st.info(f"🔍 发现Markdown文件: {file_path.name}")
                            loaded_files.append(file_path.name)
                            file_chunks = processor.process_markdown_file(str(file_path))
                            if file_chunks:
                                documents.extend(file_chunks)
                                st.success(f"✓ {file_path.name}: 加载了 {len(file_chunks)} 个文本块")
                
                if documents:
                    with st.spinner("正在生成文本嵌入..."):
                        texts = [doc["text"] for doc in documents]
                        embeddings = st.session_state.embedding_model.embed_batch(texts)
                    
                    with st.spinner("正在存储到向量数据库..."):
                        result = st.session_state.vector_db.insert_documents(documents, embeddings)
                    
                    if result:
                        st.session_state.knowledge_loaded = True
                        st.success(f"✅ 成功加载 {len(documents)} 个文本块到知识库！")
                        
                        # 显示加载的文件列表
                        unique_files = list(set([doc["source"].split("/")[-1] for doc in documents]))
                        st.info(f"📁 加载的文件: {', '.join(unique_files)}")
                    else:
                        st.error("❌ 存储到向量数据库失败")
                else:
                    if loaded_files:
                        st.warning("⚠ 找到了一些文件，但未能提取文本内容")
                        st.info("找到的文件: " + ", ".join(loaded_files))
                    else:
                        st.warning("⚠ 未找到医疗知识文件，请上传文件或创建知识库")
                        st.info("支持的文件格式: .json, .parquet, .html, .htm, .md, .txt")
                    
    except Exception as e:
        st.error(f"❌ 加载知识库失败: {str(e)}")
        import traceback
        st.error("详细错误信息:")
        st.code(traceback.format_exc())

def clear_database():
    if st.session_state.vector_db:
        st.session_state.vector_db.clear_collection()
        st.session_state.knowledge_loaded = False
        st.success("数据库已清空")

if initialize_btn:
    initialize_system()

if clear_btn:
    clear_database()

if load_knowledge_btn:
    load_knowledge_base()

st.header("🔍 医疗问题查询")

example_questions = [
    "高血压的症状有哪些？",
    "糖尿病应该如何预防？",
    "感冒和流感的区别是什么？",
    "心脏病有哪些危险因素？",
    "如何控制血糖水平？"
]

st.subheader("示例问题")
example_cols = st.columns(len(example_questions))
for idx, (col, question) in enumerate(zip(example_cols, example_questions)):
    with col:
        if st.button(question, key=f"example_{idx}", use_container_width=True):
            st.session_state.query_input = question

query = st.text_area(
    "请输入您的医疗问题：",
    value=st.session_state.get("query_input", ""),
    height=100,
    placeholder="例如：高血压的症状有哪些？如何治疗？"
)

col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    query_btn = st.button("🚀 开始查询", type="primary", use_container_width=True)

with col2:
    clear_query_btn = st.button("🗑️ 清除查询", type="secondary", use_container_width=True)

if query_btn and query:
    if not st.session_state.initialized:
        st.warning("请先初始化系统")
    elif not st.session_state.knowledge_loaded:
        st.warning("请先加载知识库")
    else:
        with st.spinner("正在检索相关信息并生成回答..."):
            result = st.session_state.rag_pipeline.query(query, top_k=top_k)
            
            st.session_state.query_history.insert(0, {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "question": query,
                "response": result["response"]
            })
            
            st.subheader("🤖 生成的回答")
            st.markdown(f"**问题:** {query}")
            st.markdown("**回答:**")
            st.success(result["response"])
            
            with st.expander("📚 查看检索到的相关文档"):
                for i, doc in enumerate(result["retrieved_documents"], 1):
                    source_name = doc["source"].split("/")[-1] if "/" in doc["source"] else doc["source"]
                    st.markdown(f"**文档 {i}** (相关性: {doc['score']:.3f}, 来源: {source_name})")
                    st.text(doc["text"][:300] + "..." if len(doc["text"]) > 300 else doc["text"])
                    st.divider()

if clear_query_btn:
    st.session_state.query_input = ""
    st.rerun()

if st.session_state.query_history:
    st.header("📜 查询历史")
    
    for idx, record in enumerate(st.session_state.query_history[:5]):
        with st.expander(f"{record['timestamp']} - {record['question']}"):
            st.markdown(f"**问题:** {record['question']}")
            st.markdown(f"**回答:** {record['response']}")

with st.expander("ℹ️ 系统信息"):
    st.markdown("""
    ### 医疗检索增强生成系统
    
    **系统功能：**
    - 基于Milvus Lite的向量存储和检索
    - 使用预训练模型进行文本嵌入
    - HTML/Markdown文档自动处理
    - 中文医疗问题智能问答
    
    **技术栈：**
    - 向量数据库: Milvus Lite
    - 嵌入模型: text2vec-large-chinese
    - 生成模型: GPT-2 Chinese
    - 前端框架: Streamlit
    
    **使用说明：**
    1. 点击"初始化系统"启动所有组件
    2. 上传医疗知识文档或使用默认知识库
    3. 输入医疗问题开始查询
    4. 系统将检索相关知识并生成回答
    """)

st.divider()
st.markdown(
    """
    <div style='text-align: center'>
        <p>医疗检索增强生成系统 | Medical RAG System | 基于 Milvus Lite 和预训练语言模型</p>
    </div>
    """,
    unsafe_allow_html=True
)