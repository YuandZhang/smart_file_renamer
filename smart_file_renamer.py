import os
import glob
import shutil
import tempfile
import uuid
from datetime import datetime
import gradio as gr
import lazyllm
from lazyllm import pipeline, bind, Document, Retriever, OnlineEmbeddingModule, OnlineChatModule, SentenceSplitter

class SmartFileRenamer:
    def __init__(self, target_dir="./files_to_rename", db_dir="./db_renamer"):
        self.target_dir = target_dir
        self.db_dir = db_dir
        self.prompt = """
你是一个智能文件命名助手。
请根据文件内容，生成一个简洁、准确、有意义的文件名。

【要求】
1. 文件名应该反映文件的核心内容或主题；
2. 使用中文或英文，简洁明了，不超过30个字符；
3. 避免使用特殊字符，可使用下划线或连字符；
4. 如果是报告类文件，可包含日期或版本信息；
5. 只返回文件名，不要包含文件扩展名；
6. 不要添加任何解释说明，只返回文件名本身。

【文件内容】
{context_str}

【输出】
请直接输出建议的文件名（不含扩展名）：
"""
    
    def _get_files_to_rename(self):
        """
        获取目标目录中的所有PDF文件
        :return: 文件列表
        """
        if not os.path.exists(self.target_dir):
            os.makedirs(self.target_dir)
            return []
        
        # 支持多种文件格式
        file_patterns = ["*.pdf", "*.docx", "*.txt", "*.md"]
        all_files = []
        for pattern in file_patterns:
            all_files.extend(glob.glob(os.path.join(self.target_dir, pattern)))
        
        return all_files
    
    def _analyze_single_file(self, file_path):
        """
        分析单个文件并生成建议的文件名
        :param file_path: 文件路径
        :return: 建议的文件名（不含扩展名）
        """
        # 为每次分析创建唯一的临时目录和数据库
        unique_id = uuid.uuid4().hex[:8]
        temp_dir = tempfile.mkdtemp(prefix=f"file_renamer_{unique_id}_")
        temp_db_dir = tempfile.mkdtemp(prefix=f"db_renamer_{unique_id}_")
        
        try:
            # 复制文件到临时目录
            temp_file = os.path.join(temp_dir, os.path.basename(file_path))
            shutil.copy2(file_path, temp_file)
            
            # 创建独立的数据库配置
            store_conf = {
                'segment_store': {
                    'type': 'map',
                    'kwargs': {
                        'uri': os.path.join(temp_db_dir, 'segment_store.db'),
                    },
                },
                'vector_store': {
                    'type': 'chromadb',
                    'kwargs': {
                        'dir': os.path.join(temp_db_dir, 'chromadb'),
                        'index_kwargs': {
                            'hnsw': {
                                'space': 'cosine',
                                'ef_construction': 100,
                            }
                        }
                    },
                },
            }
            
            # 创建文档对象
            doc = Document(
                dataset_path=temp_dir,
                embed=lazyllm.OnlineEmbeddingModule(source='qwen'),
                manager=False,
                store_conf=store_conf
            )
            
            # 创建句子分割器
            doc.create_node_group(name="sentences", transform=SentenceSplitter, chunk_size=512, chunk_overlap=50)
            
            # 构建pipeline
            with pipeline() as ppl:
                ppl.retriever = Retriever(doc, group_name='sentences', similarity="cosine", topk=3, output_format='content')
                ppl.formatter = (lambda context, query: dict(context_str=str(context), query=query)) | bind(query=ppl.input)
                ppl.llm = OnlineChatModule(source='qwen', stream=False).prompt(
                    lazyllm.ChatPrompter(self.prompt, extra_keys=["context_str"])
                )
            
            # 执行查询以生成文件名
            query = f"请为这个文件生成一个合适的文件名"
            result = ppl(query)
            
            # 清理结果，移除可能的引号和空格
            suggested_name = result.strip().strip('"').strip("'").strip()
            
            return suggested_name
        finally:
            # 清理临时文件和数据库
            try:
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir, ignore_errors=True)
                if os.path.exists(temp_db_dir):
                    shutil.rmtree(temp_db_dir, ignore_errors=True)
            except Exception as e:
                print(f"清理临时文件时出错: {e}")
    
    def rename_files(self, preview_only=True):
        """
        批量重命名文件
        :param preview_only: 是否仅预览，不实际重命名
        :return: 重命名结果列表
        """
        files = self._get_files_to_rename()
        
        if not files:
            return "目标目录中没有找到可重命名的文件。"
        
        results = []
        results.append(f"找到 {len(files)} 个文件待处理：\n")
        
        for file_path in files:
            original_name = os.path.basename(file_path)
            file_ext = os.path.splitext(original_name)[1]
            
            try:
                # 分析文件并生成建议名称
                suggested_name = self._analyze_single_file(file_path)
                new_filename = f"{suggested_name}{file_ext}"
                new_path = os.path.join(self.target_dir, new_filename)
                
                # 检查文件名冲突
                if os.path.exists(new_path) and new_path != file_path:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    new_filename = f"{suggested_name}_{timestamp}{file_ext}"
                    new_path = os.path.join(self.target_dir, new_filename)
                
                if not preview_only:
                    # 实际重命名
                    os.rename(file_path, new_path)
                    results.append(f"✅ {original_name} → {new_filename}")
                else:
                    # 仅预览
                    results.append(f"📝 {original_name} → {new_filename}")
            
            except Exception as e:
                results.append(f"❌ {original_name} - 错误: {str(e)}")
        
        return "\n".join(results)
    
    def rename_single_file(self, file_path, preview_only=True, save_dir=None):
        """
        重命名单个文件
        :param file_path: 文件路径
        :param preview_only: 是否仅预览
        :param save_dir: 保存目录，如果为None则使用原文件所在目录
        :return: 重命名结果
        """
        if not os.path.exists(file_path):
            return f"文件不存在: {file_path}"
        
        original_name = os.path.basename(file_path)
        file_ext = os.path.splitext(original_name)[1]
        
        # 确定保存目录
        if save_dir is None or save_dir.strip() == "":
            save_dir = os.path.dirname(file_path)
        else:
            # 确保保存目录存在
            os.makedirs(save_dir, exist_ok=True)
        
        try:
            suggested_name = self._analyze_single_file(file_path)
            new_filename = f"{suggested_name}{file_ext}"
            new_path = os.path.join(save_dir, new_filename)
            
            # 检查文件名冲突
            if os.path.exists(new_path) and new_path != file_path:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                new_filename = f"{suggested_name}_{timestamp}{file_ext}"
                new_path = os.path.join(save_dir, new_filename)
            
            if not preview_only:
                # 复制文件到目标位置并重命名
                if os.path.dirname(file_path) == save_dir:
                    # 同一目录，直接重命名
                    os.rename(file_path, new_path)
                else:
                    # 不同目录，复制到新位置
                    shutil.copy2(file_path, new_path)
                return f"✅ 重命名成功:\n原文件名: {original_name}\n新文件名: {new_filename}\n保存位置: {new_path}"
            else:
                return f"📝 建议文件名:\n原文件名: {original_name}\n新文件名: {new_filename}\n将保存到: {save_dir}"
        
        except Exception as e:
            return f"❌ 处理失败: {str(e)}"

# 创建 Gradio 界面
def create_gradio_interface():
    # 初始化系统
    renamer = SmartFileRenamer()
    
    def batch_rename_wrapper(preview_mode):
        preview = (preview_mode == "仅预览")
        return renamer.rename_files(preview_only=preview)
    
    def single_rename_wrapper(file, preview_mode, save_directory):
        if file is None:
            return "请先上传文件"
        preview = (preview_mode == "仅预览")
        # 如果没有指定保存目录，使用默认的 target_dir
        if not save_directory or save_directory.strip() == "":
            save_directory = renamer.target_dir
        return renamer.rename_single_file(file.name, preview_only=preview, save_dir=save_directory)
    
    # 创建 Gradio 界面
    with gr.Blocks(title="智能文件自动命名系统") as demo:
        gr.Markdown("# 🤖 智能文件自动命名系统")
        gr.Markdown("基于RAG技术，自动分析文件内容并生成有意义的文件名")
        
        with gr.Tabs():
            # 批量重命名标签页
            with gr.TabItem("📁 批量重命名"):
                gr.Markdown(f"### 目标目录: `{renamer.target_dir}`")
                gr.Markdown("将文件放入上述目录，系统会自动分析并建议新文件名")
                
                with gr.Row():
                    preview_mode_batch = gr.Radio(
                        choices=["仅预览", "执行重命名"],
                        value="仅预览",
                        label="操作模式"
                    )
                    btn_batch = gr.Button("开始处理", variant="primary")
                
                output_batch = gr.Textbox(label="处理结果", lines=15, interactive=False)
                
                btn_batch.click(
                    fn=batch_rename_wrapper,
                    inputs=[preview_mode_batch],
                    outputs=output_batch
                )
            
            # 单文件重命名标签页
            with gr.TabItem("📄 单文件重命名"):
                gr.Markdown("### 上传单个文件进行智能命名")
                
                with gr.Row():
                    with gr.Column():
                        file_input = gr.File(label="上传文件", file_types=[".pdf", ".docx", ".txt", ".md"])
                        save_dir_input = gr.Textbox(
                            label="保存目录（留空则保存到默认目录）",
                            placeholder=f"例如: {renamer.target_dir}",
                            value=renamer.target_dir
                        )
                        preview_mode_single = gr.Radio(
                            choices=["仅预览", "执行重命名"],
                            value="仅预览",
                            label="操作模式"
                        )
                        btn_single = gr.Button("分析并命名", variant="primary")
                    
                    with gr.Column():
                        output_single = gr.Textbox(label="处理结果", lines=10, interactive=False)
                
                btn_single.click(
                    fn=single_rename_wrapper,
                    inputs=[file_input, preview_mode_single, save_dir_input],
                    outputs=output_single
                )
        
        gr.Markdown("---")
        gr.Markdown("💡 **提示**: 建议先使用'仅预览'模式查看建议的文件名，确认无误后再执行重命名")
    
    return demo

# 启动 Gradio 应用
if __name__ == "__main__":
    demo = create_gradio_interface()
    demo.launch(server_name="0.0.0.0", server_port=7861)
