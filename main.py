import os
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

HF_TOKEN = os.environ.get("HF_TOKEN")
MODEL_ID = "karim2891/peak-core-v1.1"
HF_API_URL = f"https://api-inference.huggingface.co/models/{MODEL_ID}"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    system_prompt: str = "أنت PEAK-Core 1.1، ذكاء اصطناعي شخصي ومستقل مملوك لـ THE PEAK."
    message: str
    history: list = []
    temperature: float = 0.2

@app.get("/")
def health():
    return {"status": "online", "model": "PEAK-Core 1.1", "host": "Render"}

@app.post("/chat")
def chat(req: ChatRequest):
    # بناء النص بنمط المحادثة
    prompt = f"<|im_start|>system\n{req.system_prompt}<|im_end|>\n"
    for m in req.history[-6:]:
        role = m.get("role", "user")
        content = m.get("content", "")
        prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    prompt += f"<|im_start|>user\n{req.message}<|im_end|>\n<|im_start|>assistant\n"

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 200,
            "temperature": max(req.temperature, 0.05),
            "return_full_text": False
        }
    }

    try:
        res = requests.post(HF_API_URL, headers=headers, json=payload, timeout=45)
        data = res.json()

        if isinstance(data, list) and len(data) > 0 and "generated_text" in data[0]:
            reply = data[0]["generated_text"].replace("<|im_end|>", "").strip()
            return {"reply": reply}
        elif isinstance(data, dict) and "error" in data:
            return {"reply": f"⏳ النموذج جاري تحميله أو حدث خطأ: {data['error']}"}
        else:
            return {"reply": str(data)}
    except Exception as e:
        return {"reply": f"❌ خطأ في الاتصال: {str(e)}"}
