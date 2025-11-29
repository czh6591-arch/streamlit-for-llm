import streamlit as st
import asyncio
import time
from model_hub import ModelHub, ModelResult
from utilities import load_css
import matplotlib.pyplot as plt
import numpy as np

# Set page configuration
st.set_page_config(page_title="Multi-Model Chat", page_icon="🤖", layout="wide")

# Load custom CSS
load_css()

# Initialize API keys
if "api_keys" not in st.session_state:
    st.session_state.api_keys = {}

# Initialize ModelHub
if "model_hub" not in st.session_state:
    st.session_state.model_hub = ModelHub(st.session_state.api_keys)

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Initialize selected models
if "selected_models" not in st.session_state:
    st.session_state.selected_models = []

# Initialize model parameters
if "model_params" not in st.session_state:
    st.session_state.model_params = {
        "openai": {
            "model": "gpt-3.5-turbo",
            "max_tokens": 1024,
            "temperature": 0.7
        },
        "anthropic": {
            "model": "claude-3-sonnet-20240229",
            "max_tokens": 1024,
            "temperature": 0.7
        },
        "gemini": {
            "model": "gemini-pro",
            "temperature": 0.7
        }
    }

# Sidebar for model selection and configuration
with st.sidebar:
    st.title("Multi-Model Configuration")
    
    # API Key Configuration
    st.subheader("API Key Configuration")
    
    # OpenAI API Key
    openai_key = st.text_input("OpenAI API Key", value=st.session_state.api_keys.get("openai", ""), type="password")
    if openai_key != st.session_state.api_keys.get("openai", ""):
        st.session_state.api_keys["openai"] = openai_key
        # Reinitialize ModelHub with new API key
        st.session_state.model_hub = ModelHub(st.session_state.api_keys)
        # Clear chat history to avoid conflicts
        st.session_state.chat_history = []
    
    # Anthropic API Key
    anthropic_key = st.text_input("Anthropic API Key", value=st.session_state.api_keys.get("anthropic", ""), type="password")
    if anthropic_key != st.session_state.api_keys.get("anthropic", ""):
        st.session_state.api_keys["anthropic"] = anthropic_key
        # Reinitialize ModelHub with new API key
        st.session_state.model_hub = ModelHub(st.session_state.api_keys)
        # Clear chat history to avoid conflicts
        st.session_state.chat_history = []
    
    # Google API Key (for Gemini)
    gemini_key = st.text_input("Google API Key (Gemini)", value=st.session_state.api_keys.get("gemini", ""), type="password")
    if gemini_key != st.session_state.api_keys.get("gemini", ""):
        st.session_state.api_keys["gemini"] = gemini_key
        # Reinitialize ModelHub with new API key
        st.session_state.model_hub = ModelHub(st.session_state.api_keys)
        # Clear chat history to avoid conflicts
        st.session_state.chat_history = []
    
    # Model selection
    st.subheader("Select Models")
    supported_providers = st.session_state.model_hub.get_supported_providers()
    
    if not supported_providers:
        st.warning("No LLM providers found. Please install the required packages.")
    else:
        for provider in supported_providers:
            selected = st.checkbox(provider.capitalize(), key=f"select_{provider}")
            if selected and provider not in st.session_state.selected_models:
                st.session_state.selected_models.append(provider)
            elif not selected and provider in st.session_state.selected_models:
                st.session_state.selected_models.remove(provider)
    
    # Model parameters
    st.subheader("Model Parameters")
    
    for provider in supported_providers:
        if provider in st.session_state.selected_models:
            with st.expander(f"{provider.capitalize()} Parameters"):
                if provider == "openai":
                    st.session_state.model_params[provider]["model"] = st.selectbox(
                        "Model", ["gpt-3.5-turbo", "gpt-4"], 
                        index=0 if st.session_state.model_params[provider]["model"] == "gpt-3.5-turbo" else 1
                    )
                    st.session_state.model_params[provider]["max_tokens"] = st.slider(
                        "Max Tokens", min_value=128, max_value=4096, 
                        value=st.session_state.model_params[provider]["max_tokens"],
                        key=f"{provider}_max_tokens"
                    )
                    st.session_state.model_params[provider]["temperature"] = st.slider(
                        "Temperature", min_value=0.0, max_value=1.0, step=0.1, 
                        value=st.session_state.model_params[provider]["temperature"],
                        key=f"{provider}_temperature"
                    )
                elif provider == "anthropic":
                    st.session_state.model_params[provider]["model"] = st.selectbox(
                        "Model", ["claude-3-sonnet-20240229", "claude-3-opus-20240229", "claude-3-haiku-20240307"],
                        index=0 if st.session_state.model_params[provider]["model"] == "claude-3-sonnet-20240229" else 1
                    )
                    st.session_state.model_params[provider]["max_tokens"] = st.slider(
                        "Max Tokens", min_value=128, max_value=4096, 
                        value=st.session_state.model_params[provider]["max_tokens"],
                        key=f"{provider}_max_tokens"
                    )
                    st.session_state.model_params[provider]["temperature"] = st.slider(
                        "Temperature", min_value=0.0, max_value=1.0, step=0.1, 
                        value=st.session_state.model_params[provider]["temperature"],
                        key=f"{provider}_temperature"
                    )
                elif provider == "gemini":
                    st.session_state.model_params[provider]["model"] = st.selectbox(
                        "Model", ["gemini-pro", "gemini-1.5-pro-preview-0409"],
                        index=0 if st.session_state.model_params[provider]["model"] == "gemini-pro" else 1
                    )
                    st.session_state.model_params[provider]["temperature"] = st.slider(
                        "Temperature", min_value=0.0, max_value=1.0, step=0.1, 
                        value=st.session_state.model_params[provider]["temperature"],
                        key=f"{provider}_temperature"
                    )

# Main chat interface
st.title("Multi-Model Chat")
st.write("Chat with multiple AI models simultaneously!")

# Chat history display
for message in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(message["user"])
    with st.chat_message("assistant"):
        for model_name, response in message["responses"].items():
            with st.expander(f"{model_name}", expanded=True):
                st.write(response)

# User input
if prompt := st.chat_input("Type your message..."):
    # Add user message to chat history
    with st.chat_message("user"):
        st.write(prompt)
    
    # Prepare model configurations
    model_configs = []
    for provider in st.session_state.selected_models:
        config = {
            "provider": provider,
            "model": st.session_state.model_params[provider]["model"],
            "params": {k: v for k, v in st.session_state.model_params[provider].items() if k != "model"}
        }
        model_configs.append(config)
    
    # Display assistant response container
    with st.chat_message("assistant"):
        # Create placeholders for each model's response
        response_placeholders = {}
        for provider in st.session_state.selected_models:
            model_name = f"{provider.capitalize()} {st.session_state.model_params[provider]["model"]}"
            response_placeholders[model_name] = st.expander(f"{model_name} (processing...)", expanded=True)
            response_placeholders[model_name].write("<div style='color: #666;'>Processing...</div>", unsafe_allow_html=True)
        
        # Create performance monitoring section
        performance_placeholder = st.empty()
        
        # Run parallel inference
        start_time = time.time()
        
        # Use asyncio.run since Streamlit doesn't support native async functions
        results = asyncio.run(st.session_state.model_hub.run_parallel_inference(prompt, model_configs))
        
        parallel_time = time.time() - start_time
        
        # Update responses in place
        responses = {}
        performance_data = {}
        
        for result in results:
            responses[result.model_name] = result.response if result.success else f"Error: {result.error}"
            
            # Update response placeholder
            if result.model_name in response_placeholders:
                with response_placeholders[result.model_name]:
                    st.empty()  # Clear processing message
                    if result.success:
                        st.write(result.response)
                    else:
                        st.error(f"Error: {result.error}")
            
            # Collect performance data
            if result.success:
                performance_data[result.model_name] = {
                    "time_taken": result.time_taken,
                    "tokens_used": result.tokens_used,
                    "throughput": result.tokens_used / result.time_taken if result.tokens_used and result.time_taken else 0
                }
        
        # Update performance monitoring
        if performance_data:
            with performance_placeholder:
                st.subheader("Model Performance Monitoring")
                col1, col2 = st.columns(2)
                
                with col1:
                    # Time taken bar chart
                    model_names = list(performance_data.keys())
                    times = [data["time_taken"] for data in performance_data.values()]
                    
                    fig, ax = plt.subplots(figsize=(10, 5))
                    bars = ax.bar(model_names, times, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
                    ax.set_ylabel('Time Taken (seconds)')
                    ax.set_title('Model Response Time')
                    ax.set_xticks(rotation=45, ha='right')
                    
                    # Add labels to bars
                    for bar in bars:
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                                f'{height:.2f}s',
                                ha='center', va='bottom')
                    
                    st.pyplot(fig)
                
                with col2:
                    # Throughput bar chart
                    throughputs = [data["throughput"] for data in performance_data.values()]
                    
                    fig, ax = plt.subplots(figsize=(10, 5))
                    bars = ax.bar(model_names, throughputs, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
                    ax.set_ylabel('Throughput (tokens/sec)')
                    ax.set_title('Model Throughput')
                    ax.set_xticks(rotation=45, ha='right')
                    
                    # Add labels to bars
                    for bar in bars:
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                                f'{height:.1f} tokens/s',
                                ha='center', va='bottom')
                    
                    st.pyplot(fig)
                
                # Performance metrics table
                st.write("### Performance Metrics")
                metrics_table = []
                for model_name, data in performance_data.items():
                    metrics_table.append({
                        "Model": model_name,
                        "Time Taken (s)": f"{data['time_taken']:.2f}",
                        "Tokens Used": data['tokens_used'] or "N/A",
                        "Throughput (tokens/s)": f"{data['throughput']:.1f}" if data['throughput'] > 0 else "N/A"
                    })
                st.table(metrics_table)
                
                # Parallel inference time
                st.write(f"**Total Parallel Time**: {parallel_time:.2f} seconds")
    
    # Add responses to chat history
    st.session_state.chat_history.append({"user": prompt, "responses": responses})