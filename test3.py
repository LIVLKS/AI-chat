# deepseek_chatbot_stream.py
import gradio as gr
from openai import OpenAI

DEEPSEEK_API_KEY = "已省略，请自行添加"
MODEL_NAME = "deepseek-chat"
BASE_URL = "https://api.deepseek.com"
SYSTEM_PROMPT = "You are a helpful assistant."

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=BASE_URL)

def chat_with_deepseek(message, history):

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for item in history:
        if isinstance(item, dict):
            if "role" in item and "content" in item:
                messages.append(item)
        elif isinstance(item, (list, tuple)):
            if len(item) >= 2:
                user_msg, assistant_msg = item[0], item[1]
                if user_msg is not None:
                    messages.append({"role": "user", "content": user_msg})
                if assistant_msg is not None:
                    messages.append({"role": "assistant", "content": assistant_msg})

    messages.append({"role": "user", "content": message})

    try:
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            stream=True,
            temperature=0.7,
        )

        partial_response = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                partial_response += chunk.choices[0].delta.content
                yield partial_response

    except Exception as e:
        error_msg = f"调用 API 出错：{str(e)}"
        yield error_msg

demo = gr.ChatInterface(
    fn=chat_with_deepseek,
    title="DeepSeek 流式聊天机器人",
    description="基于 DeepSeek API 的智能助手（逐字输出）",
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)