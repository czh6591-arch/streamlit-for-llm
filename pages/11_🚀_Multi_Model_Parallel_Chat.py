import streamlit as st
import asyncio
import time
import pandas as pd
import plotly.express as px
from utilities import load_css
from model_hub import ModelHub, ModelConfig, OpenAIModel, AnthropicModel, GeminiModel, ModelResponse

st.set_page_config(page_title="Multi-Model Parallel Chat", page_icon="🚀", layout="wide")
load_css()

# Initialize session state
if "model_hub" not in st.session_state:
    st.session_state.model_hub = ModelHub()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "performance_data" not in st.session_state:
    st.session_state.performance_data = []
if "mock_mode" not in st.session_state:
    st.session_state.mock_mode = True

# Sidebar configuration
with st.sidebar:
    st.title("⚙️ 模型配置")
    
    # Mock mode toggle
    st.session_state.mock_mode = st.toggle("🧪 测试模式 (Mock Mode)", value=True, help="启用后无需API Key即可体验多模型并行功能")
    st.session_state.model_hub.set_mock_mode(st.session_state.mock_mode)
    
    st.divider()
    
    # Model selection
    st.subheader("🤖 选择模型")
    selected_models = []
    
    # OpenAI
    with st.expander("OpenAI (GPT-4o)", expanded=True):
        use_openai = st.checkbox("启用 OpenAI", value=True)
        if use_openai:
            openai_api_key = st.text_input("OpenAI API Key", type="password", disabled=st.session_state.mock_mode)
            openai_max_tokens = st.slider("Max Tokens", min_value=128, max_value=4096, value=1024, step=128)
            openai_temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.1)
            selected_models.append(("openai", openai_api_key, openai_max_tokens, openai_temperature))
    
    # Anthropic
    with st.expander("Anthropic (Claude 3 Opus)", expanded=True):
        use_anthropic = st.checkbox("启用 Anthropic", value=True)
        if use_anthropic:
            anthropic_api_key = st.text_input("Anthropic API Key", type="password", disabled=st.session_state.mock_mode)
            anthropic_max_tokens = st.slider("Max Tokens ", min_value=128, max_value=4096, value=1024, step=128, key="anthropic_max")
            anthropic_temperature = st.slider("Temperature ", min_value=0.0, max_value=1.0, value=0.7, step=0.1, key="anthropic_temp")
            selected_models.append(("anthropic", anthropic_api_key, anthropic_max_tokens, anthropic_temperature))
    
    # Gemini
    with st.expander("Google (Gemini 1.5 Pro)", expanded=True):
        use_gemini = st.checkbox("启用 Gemini", value=True)
        if use_gemini:
            gemini_api_key = st.text_input("Google Gemini API Key", type="password", disabled=st.session_state.mock_mode)
            gemini_max_tokens = st.slider("Max Tokens  ", min_value=128, max_value=4096, value=1024, step=128, key="gemini_max")
            gemini_temperature = st.slider("Temperature  ", min_value=0.0, max_value=2.0, value=0.7, step=0.1, key="gemini_temp")
            selected_models.append(("gemini", gemini_api_key, gemini_max_tokens, gemini_temperature))
    
    # Update model hub
    st.session_state.model_hub.models.clear()
    
    for model_info in selected_models:
        model_type, api_key, max_tokens, temperature = model_info
        if model_type == "openai":
            config = ModelConfig(
                model_name="OpenAI (GPT-4o)",
                api_key=api_key,
                max_tokens=max_tokens,
                temperature=temperature
            )
            st.session_state.model_hub.add_model(OpenAIModel(config))
        elif model_type == "anthropic":
            config = ModelConfig(
                model_name="Anthropic (Claude 3 Opus)",
                api_key=api_key,
                max_tokens=max_tokens,
                temperature=temperature
            )
            st.session_state.model_hub.add_model(AnthropicModel(config))
        elif model_type == "gemini":
            config = ModelConfig(
                model_name="Google (Gemini 1.5 Pro)",
                api_key=api_key,
                max_tokens=max_tokens,
                temperature=temperature
            )
            st.session_state.model_hub.add_model(GeminiModel(config))
    
    st.divider()
    
    # Clear chat
    if st.button("🗑️ 清空聊天记录", type="secondary"):
        st.session_state.chat_history = []
        st.session_state.performance_data = []
        st.rerun()

# Main page
st.title("🚀 多模型并行聊天")
st.markdown("同时调用多个AI模型，并行生成回复，让您一次性获取多个AI的智慧！")

# Performance monitoring section
col1, col2 = st.columns([2, 1])

with col2:
    performance_placeholder = st.empty()
    
    # Show last performance data if available
    if st.session_state.performance_data:
        last_perf = st.session_state.performance_data[-1]
        with performance_placeholder.container():
            st.subheader("📊 实时性能监控")
            
            # Overall stats
            st.metric("⏱️ 总并行耗时", f"{last_perf['total_duration']:.2f}s")
            
            # Model performance
            perf_data = {
                "模型": [m["name"] for m in last_perf["models"]],
                "耗时 (s)": [m["duration"] for m in last_perf["models"]],
                "Token 总数": [m["tokens"] for m in last_perf["models"]],
                "吞吐量 (tokens/sec)": [m["tokens"] / m["duration"] if m["duration"] > 0 else 0 for m in last_perf["models"]]
            }
            
            df = pd.DataFrame(perf_data)
            
            # Duration bar chart
            st.subheader("单模型耗时")
            fig_duration = px.bar(df, x="模型", y="耗时 (s)", color="模型",
                                 color_discrete_map={
                                     "OpenAI (GPT-4o)": "#10a37f",
                                     "Anthropic (Claude 3 Opus)": "#005ff8",
                                     "Google (Gemini 1.5 Pro)": "#8e75c8"
                                 })
            st.plotly_chart(fig_duration, use_container_width=True, height=200)
            
            # Throughput chart
            st.subheader("吞吐量 (tokens/sec)")
            fig_throughput = px.bar(df, x="模型", y="吞吐量 (tokens/sec)", color="模型",
                                   color_discrete_map={
                                       "OpenAI (GPT-4o)": "#10a37f",
                                       "Anthropic (Claude 3 Opus)": "#005ff8",
                                       "Google (Gemini 1.5 Pro)": "#8e75c8"
                                   })
            st.plotly_chart(fig_throughput, use_container_width=True, height=200)
            
            # Detailed stats table
            st.subheader("详细统计")
            st.dataframe(df, use_container_width=True, hide_index=True)

with col1:
    # Chat history
    chat_container = st.container(height=500)
    
    with chat_container:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.markdown(message["content"])
                else:
                    with st.expander(f"🤖 {message['model_name']} - 耗时: {message['duration']:.2f}s"):
                        if message["success"]:
                            st.markdown(message["content"])
                            if message["total_tokens"] > 0:
                                st.caption(f"Token 使用量: {message['total_tokens']} (Prompt: {message['prompt_tokens']}, Completion: {message['completion_tokens']})")
                        else:
                            st.error(f"调用失败: {message['error']}")

    # Chat input
    if prompt := st.chat_input("请输入您的问题..."):
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt
        })
        
        # Handle model execution immediately after receiving prompt
        with chat_container:
            with st.spinner("🚀 所有模型并行思考中..."):
                start_time = time.time()
                
                # Run parallel model calls
                results = asyncio.run(st.session_state.model_hub.run_parallel(
                    prompt,
                    st.session_state.chat_history[:-1]  # Exclude current prompt
                ))
                
                total_duration = time.time() - start_time
                
                # Add results to chat history
                for result in results:
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "model_name": result.model_name,
                        "content": result.content,
                        "duration": result.duration,
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.total_tokens,
                        "success": result.success,
                        "error": result.error
                    })
                
                # Update performance data
                st.session_state.performance_data.append({
                    "timestamp": pd.Timestamp.now(),
                    "total_duration": total_duration,
                    "models": [{"name": r.model_name, "duration": r.duration, "tokens": r.total_tokens} for r in results]
                })
        
        # Update performance dashboard
        with performance_placeholder.container():
            st.subheader("📊 实时性能监控")
            
            # Overall stats
            st.metric("⏱️ 总并行耗时", f"{total_duration:.2f}s")
            
            # Model performance
            if results:
                perf_data = {
                    "模型": [r.model_name for r in results],
                    "耗时 (s)": [r.duration for r in results],
                    "Token 总数": [r.total_tokens for r in results],
                    "吞吐量 (tokens/sec)": [r.total_tokens / r.duration if r.duration > 0 else 0 for r in results]
                }
                
                df = pd.DataFrame(perf_data)
                
                # Duration bar chart
                st.subheader("单模型耗时")
                fig_duration = px.bar(df, x="模型", y="耗时 (s)", color="模型",
                                     color_discrete_map={
                                         "OpenAI (GPT-4o)": "#10a37f",
                                         "Anthropic (Claude 3 Opus)": "#005ff8",
                                         "Google (Gemini 1.5 Pro)": "#8e75c8"
                                     })
                st.plotly_chart(fig_duration, use_container_width=True, height=200)
                
                # Throughput chart
                st.subheader("吞吐量 (tokens/sec)")
                fig_throughput = px.bar(df, x="模型", y="吞吐量 (tokens/sec)", color="模型",
                                       color_discrete_map={
                                           "OpenAI (GPT-4o)": "#10a37f",
                                           "Anthropic (Claude 3 Opus)": "#005ff8",
                                           "Google (Gemini 1.5 Pro)": "#8e75c8"
                                       })
                st.plotly_chart(fig_throughput, use_container_width=True, height=200)
                
                # Detailed stats table
                st.subheader("详细统计")
                st.dataframe(df, use_container_width=True, hide_index=True)
                
        # Rerun to update chat display with new assistant messages
        st.rerun()

# Handle case where we have unprocessed user messages (page refresh)
if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
    last_prompt = st.session_state.chat_history[-1]["content"]
    
    # Automatically process the pending user message
    with chat_container:
        with st.spinner("🚀 恢复未完成的模型调用..."):
            start_time = time.time()
            
            # Run parallel model calls
            results = asyncio.run(st.session_state.model_hub.run_parallel(
                last_prompt,
                st.session_state.chat_history[:-1]  # Exclude current prompt
            ))
            
            total_duration = time.time() - start_time
            
            # Add results to chat history
            for result in results:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "model_name": result.model_name,
                    "content": result.content,
                    "duration": result.duration,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.total_tokens,
                    "success": result.success,
                    "error": result.error
                })
            
            # Update performance data
            st.session_state.performance_data.append({
                "timestamp": pd.Timestamp.now(),
                "total_duration": total_duration,
                "models": [{"name": r.model_name, "duration": r.duration, "tokens": r.total_tokens} for r in results]
            })
    
    st.rerun()

st.divider()
st.markdown("💡 **功能特性:**")
st.markdown("- ✅ 多模型并行调用，大幅提升响应速度")
st.markdown("- ✅ 实时性能监控，直观对比各模型表现")
st.markdown("- ✅ 支持自定义各模型参数（Max Tokens, Temperature）")
st.markdown("- ✅ 测试模式无需API Key即可体验完整功能")
st.markdown("- ✅ 按完成顺序动态刷新UI结果")
