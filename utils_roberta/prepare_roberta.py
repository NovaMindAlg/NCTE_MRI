import os
from modelscope import snapshot_download

# 自定义下载路径（替换为你想保存的目录）
CUSTOM_MODEL_PATH = os.path.abspath("../roberta_base")
os.makedirs(CUSTOM_MODEL_PATH, exist_ok=True)

# ✅ 在 ModelScope 上正确存在的 roberta-base
MODEL_ID = "AI-ModelScope/roberta-base"

# # 下载模型到指定路径（cache_dir 是缓存根目录；返回值是真正的模型目录）
# LOCAL_MODEL_PATH = snapshot_download(
#     model_id=MODEL_ID,
#     cache_dir=CUSTOM_MODEL_PATH
# )

LOCAL_MODEL_PATH = CUSTOM_MODEL_PATH

# 打印实际下载路径（验证）
print("模型缓存根目录：", CUSTOM_MODEL_PATH)
print("模型实际下载路径：", LOCAL_MODEL_PATH)

from transformers import AutoTokenizer, AutoModel

# ✅ 从本地路径加载（避免再次联网）
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH, local_files_only=True)
model = AutoModel.from_pretrained(LOCAL_MODEL_PATH, local_files_only=True)

text = "Replace me by any text you'd like."
encoded_input = tokenizer(text, return_tensors="pt")
output = model(**encoded_input)

print(output.last_hidden_state.shape)
