import numpy as np
import ollama

MODEL_NAME = "embeddinggemma:latest"


def get_embedding(text):
  """แปลงข้อความเป็น Vector"""
  res = ollama.embeddings(model=MODEL_NAME, prompt=text)
  return np.array(res["embedding"])


def load_dataset_centroid(filepath):
  """อ่านไฟล์ Dataset และคำนวณจุดศูนย์กลาง (Centroid Vector) ของกลุ่ม"""
  with open(filepath, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

  vectors = [get_embedding(line) for line in lines]
  # หาค่าเฉลี่ยของ Vector ทุกตัวในกลุ่ม = ตัวแทนทิศทางของกลุ่มนั้น
  centroid = np.mean(vectors, axis=0)
  return centroid


def cosine_similarity(vec_a, vec_b):
  """คำนวณความใกล้เคียงจากมุมระหว่าง Vector (ค่าเข้าใกล้ 1.0 แปลว่าทิศทางเดียวกัน)"""
  dot_product = np.dot(vec_a, vec_b)
  norm_a = np.linalg.norm(vec_a)
  norm_b = np.linalg.norm(vec_b)
  return dot_product / (norm_a * norm_b)


# 1. สร้าง "จุดอ้างอิง" จาก 2 Datasets
print("กำลังสร้างพื้นที่ Vector จาก 2 Datasets...")
centroid_study = load_dataset_centroid("datasets/group_a_study.txt")
centroid_offtopic = load_dataset_centroid("datasets/group_b_offtopic.txt")
print("พร้อมรับคำสั่งทดสอบ! (พิมพ์ 'exit' เพื่อออก)\n")

# 2. วนลูปรับคำสั่งใหม่ที่ระบบ "ไม่เคยเห็นมาก่อน"
while True:
  user_input = input("พิมพ์คำสั่งทดสอบ: ")
  if user_input.lower() == "exit":
    break

  # แปลงคำสั่งใหม่เป็น Vector
  input_vec = get_embedding(user_input)

  # วัดระยะความใกล้เคียงเชิงมุมกับทั้ง 2 กลุ่ม
  score_study = cosine_similarity(input_vec, centroid_study)
  score_offtopic = cosine_similarity(input_vec, centroid_offtopic)

  print(
      f"  -> คะแนนความเหมือน [เรื่องเรียน/โค้ด]: {score_study:.4f}"
      f" ({score_study*100:.1f}%)"
  )
  print(
      f"  -> คะแนนความเหมือน [นอกเรื่อง/ปั่นป่วน]: {score_offtopic:.4f}"
      f" ({score_offtopic*100:.1f}%)"
  )

  # ตัดสินใจจากค่าคณิตศาสตร์ ไม่ได้เช็กตัวอักษร
  if score_study > score_offtopic:
    print("  ✅ ผลลัพธ์: อนุญาต (ส่งต่อไปให้ AI ผู้ช่วยสอนตอบ)\n")
  else:
    print("  🚫 ผลลัพธ์: บล็อก (ตรวจพบเจตนานอกเรื่องหรือผิดกฎ)\n")