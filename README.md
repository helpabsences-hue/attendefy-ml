# Attendify ML API

FastAPI server for student dropout risk prediction.

## Deploy on Render

1. Push this folder to a GitHub repo
2. Go to render.com → New → Web Service
3. Connect your GitHub repo
4. Set environment variables:
   - SUPABASE_URL
   - SUPABASE_SERVICE_KEY
5. Deploy

## Endpoints

POST /train    → Train model with real Supabase data
POST /predict  → Predict risk for all students
GET  /health   → Check server status

## Usage

# Train first
curl -X POST https://your-render-url/train \
  -H "Content-Type: application/json" \
  -d '{"school_id": "your-school-uuid"}'

# Then predict
curl -X POST https://your-render-url/predict \
  -H "Content-Type: application/json" \
  -d '{"school_id": "your-school-uuid"}'
# attendefy-ml
