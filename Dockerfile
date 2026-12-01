FROM node:22-alpine AS frontend-build
WORKDIR /frontend
COPY package.json package-lock.json ./
RUN npm ci
COPY index.html main.tsx style.css tsconfig.json ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py /app/
COPY replies.csv labels.json config.json model.onnx resume_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt reference_best.pt catalog-100k.sqlite /app/
COPY --from=frontend-build /frontend/dist /app/static
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENV CATALOG_INDEX=/app/catalog-100k.sqlite NLU_TRIAL=/app
EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "app:app"]
