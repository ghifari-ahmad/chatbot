# Gunakan image Python 3.10
FROM python:3.12-slim

# Set folder kerja di dalam kontainer
WORKDIR /app

# Salin file requirements dulu dan install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin semua file dari folder rag-api ke dalam /app di kontainer
COPY . .

# Perintah untuk menjalankan Streamlit di port 8080
# (Sesuai dengan mapping port di docker-compose.yml)
CMD ["streamlit", "run", "app.py", "--server.port=8080", "--server.address=0.0.0.0"]