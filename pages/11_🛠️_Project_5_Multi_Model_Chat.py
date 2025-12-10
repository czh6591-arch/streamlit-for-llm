import streamlit as st
import asyncio
import time
import pandas as pd
import plotly.express as px
from utilities import load_css
from model_hub import ModelHub, MockModelProvider, OpenAIModelProvider, AnthropicModelProvider, GeminiModelProvider, ModelResponse

st.set_page_config(page_title="Project 5 - Multi Model Chat", page_icon="🤖", layout="wide")
load_css()

# 初始化session state
if 'model_hub' not in st.session_state:
    st.session_state.model_hub = ModelHub()
    
if 'selected_models' not in st.session_state:
    st.session_state.selected_models = []
    
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
    
if 'performance_metrics' not in st.session_state:
    st.session_state.performance_metrics = []

# 侧边栏配置
with st.sidebar:
    st.title('🤖🧩 Multi Model Chat')
    
    # Mock模式开关
    mock_mode = st.toggle("🧪 Mock Mode (测试模式)", value=True)
    
    st.header("模型选择")
    
    # 模型选择
    available_models = []
    
    if mock_mode:
        available_models = ["Mock-GPT-4o", "Mock-Claude-3", "Mock-Gemini-1.5"]
    else:
        available_models = ["gpt-4o", "claude-3-opus-20240229", "gemini-1.5-pro"]
    
    # 多选模型
    selected_models = st.multiselect(
        "选择要调用的模型",
        available_models,
        default=st.session_state.selected_models
    )
    
    st.session_state.selected_models = selected_models
    
    # API密钥配置
    if not mock_mode:
        st.header("API密钥配置")
        openai_key = st.text_input("OpenAI API Key", type="password")
        anthropic_key = st.text_input("Anthropic API Key", type="password")
        gemini_key = st.text_input("Gemini API Key", type="password")
    
    # 模型参数配置
    st.header("模型参数")
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
    max_tokens = st.slider("Max Tokens", 128, 4096, 1024, 128)
    
    # 重新初始化模型
    if st.button("🔄 加载模型"):
        with st.spinner("正在加载模型..."):
            # 清除现有模型
            st.session_state.model_hub = ModelHub()
            
            # 添加选中的模型
            for model_name in selected_models:
                if mock_mode:
                    provider = MockModelProvider(model_name)
                else:
                    if model_name.startswith("gpt-") and openai_key:
                        provider = OpenAIModelProvider(model_name, openai_key)
                    elif model_name.startswith("claude-") and anthropic_key:
                        provider = AnthropicModelProvider(model_name, anthropic_key)
                    elif model_name.startswith("gemini-") and gemini_key:
                        provider = GeminiModelProvider(model_name, gemini_key)
                    else:
                        continue
                        
                st.session_state.model_hub.add_model(provider)
            
        st.success(f"已加载 {len(st.session_state.model_hub.get_available_models())} 个模型")

# 主面板
st.title("🤖🧩 多模型并行聊天")

# 创建性能监控面板
monitoring_tab, chat_tab = st.tabs(["📊 性能监控", "💬 聊天界面"])

with monitoring_tab:
    st.header("实时性能监控")
    
    # 实时更新的图表占位符
    live_metrics_placeholder = st.empty()
    
    # 实时更新图表
    if st.session_state.performance_metrics:
        df = pd.DataFrame(st.session_state.performance_metrics)
        
        # 创建实时更新的网格布局
        with live_metrics_placeholder.container():
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🚀 模型响应时间")
                fig_time = px.bar(df, x="model_name", y="duration", 
                                 color="model_name", 
                                 title="单模型耗时(秒)",
                                 labels={"duration": "耗时 (秒)", "model_name": "模型名称"},
                                 height=400)
                fig_time.update_layout(showlegend=False)
                st.plotly_chart(fig_time, width='stretch')
                
            with col2:
                st.subheader("📈 吞吐量 (tokens/sec)")
                df['throughput'] = df['total_tokens'] / df['duration']
                fig_throughput = px.bar(df, x="model_name", y="throughput",
                                      color="model_name", 
                                      title="吞吐量",
                                      labels={"throughput": "Tokens/秒", "model_name": "模型名称"},
                                      height=400)
                fig_throughput.update_layout(showlegend=False)
                st.plotly_chart(fig_throughput, width='stretch')
                
            col3, col4 = st.columns(2)
            
            with col3:
                st.subheader("🧮 Token使用统计")
                fig_tokens = px.bar(df, x="model_name", 
                                   y=["prompt_tokens", "completion_tokens"],
                                   barmode="group",
                                   title="Token使用量",
                                   labels={"value": "Token数量", "model_name": "模型名称"},
                                   height=400)
                st.plotly_chart(fig_tokens, width='stretch')
                
            with col4:
                st.subheader("⏱️ 并行耗时对比")
                fig_parallel = px.bar(df, x="model_name", y="total_parallel_duration",
                                    color="model_name",
                                    title="并行总耗时(秒)",
                                    labels={"total_parallel_duration": "并行耗时 (秒)", "model_name": "模型名称"},
                                    height=400)
                fig_parallel.update_layout(showlegend=False)
                st.plotly_chart(fig_parallel, width='stretch')
            
            st.subheader("📋 详细性能数据")
            st.dataframe(df, width='stretch', hide_index=True)

with chat_tab:
    # 显示聊天历史
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant"):
                with st.expander(f"📢 {message['model_name']} 回复"):
                    if message["error"]:
                        st.error(f"❌ 调用失败: {message['error']}")
                    else:
                        st.markdown(message["content"])
                    
                    # 显示性能信息
                    with st.expander("📊 性能数据"):
                        col1, col2, col3 = st.columns(3)
                        col1.metric("耗时", f"{message['duration']:.2f}s")
                        col2.metric("总Tokens", message['total_tokens'])
                        col3.metric("吞吐量", f"{message['total_tokens']/message['duration']:.1f} tokens/s")

# 聊天输入
if prompt := st.chat_input("请输入您的问题..."):
    # 添加用户消息到历史
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # 检查是否选择了模型
    if not st.session_state.selected_models:
        st.warning("请先在侧边栏选择至少一个模型！")
    else:
        with st.spinner(f"正在并行调用 {len(st.session_state.selected_models)} 个模型..."):
            start_time = time.time()
            
            # 异步调用多个模型
            async def run_models():
                responses = await st.session_state.model_hub.run_parallel(
                    prompt, 
                    st.session_state.selected_models,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return responses
            
            # 运行异步任务
            responses = asyncio.run(run_models())
            
            total_duration = time.time() - start_time
            
            # 更新UI和性能数据
            for response in responses:
                # 添加到聊天历史
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "model_name": response.model_name,
                    "content": response.content,
                    "duration": response.duration,
                    "total_tokens": response.total_tokens,
                    "error": response.error
                })
                
                # 添加到性能监控
                st.session_state.performance_metrics.append({
                    "model_name": response.model_name,
                    "duration": response.duration,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "total_tokens": response.total_tokens,
                    "timestamp": time.time(),
                    "total_parallel_duration": total_duration
                })
                
                # 实时更新性能监控图表
                with monitoring_tab:
                    with live_metrics_placeholder.container():
                        df = pd.DataFrame(st.session_state.performance_metrics)
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("🚀 模型响应时间")
                            fig_time = px.bar(df, x="model_name", y="duration", 
                                             color="model_name", 
                                             title="单模型耗时(秒)",
                                             labels={"duration": "耗时 (秒)", "model_name": "模型名称"},
                                             height=400)
                            fig_time.update_layout(showlegend=False)
                            st.plotly_chart(fig_time, width='stretch')
                            
                        with col2:
                            st.subheader("📈 吞吐量 (tokens/sec)")
                            df['throughput'] = df['total_tokens'] / df['duration']
                            fig_throughput = px.bar(df, x="model_name", y="throughput",
                                                  color="model_name", 
                                                  title="吞吐量",
                                                  labels={"throughput": "Tokens/秒", "model_name": "模型名称"},
                                                  height=400)
                            fig_throughput.update_layout(showlegend=False)
                            st.plotly_chart(fig_throughput, width='stretch')
                
                # 实时展示结果
                with st.chat_message("assistant"):
                    with st.expander(f"📢 {response.model_name} 回复"):
                        if response.error:
                            st.error(f"❌ 调用失败: {response.error}")
                        else:
                            st.markdown(response.content)
                        
                        with st.expander("📊 性能数据"):
                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric("耗时", f"{response.duration:.2f}s")
                            col2.metric("总Tokens", response.total_tokens)
                            col3.metric("吞吐量", f"{response.total_tokens/response.duration:.1f} tokens/s")
                            col4.metric("并行总耗时", f"{total_duration:.2f}s")
            
            st.success(f"✅ 所有模型调用完成！总耗时: {total_duration:.2f}秒")

# 添加使用说明
with st.expander("ℹ️ 使用说明"):
    st.markdown("""
    ### 多模型并行聊天使用指南
    1. **模型选择**: 在侧边栏选择要同时调用的多个AI模型
    2. **测试模式**: 启用Mock Mode可以在没有API Key的情况下体验功能
    3. **参数配置**: 调整Temperature和Max Tokens参数控制生成效果
    4. **加载模型**: 点击"加载模型"按钮初始化选中的模型
    5. **开始聊天**: 在底部输入框输入问题，系统会同时调用所有选中的模型
    6. **性能监控**: 切换到"性能监控"标签页查看各模型的响应时间、吞吐量等指标
    
    ### 特性
    - ⚡ 多模型并发调用，大幅提升效率
    - 📊 实时性能监控和可视化
    - 🎯 按完成顺序展示结果
    - 🛠️ 支持自定义模型参数
    - 🧪 Mock测试模式无需API Key
    """)