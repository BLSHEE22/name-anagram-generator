# Deployment Guide - Name Anagram Generator Web

## Quick Start (Development)

### Prerequisites
- Python 3.8+
- Virtual environment with existing dependencies
- Flask and Flask-CORS installed

### Local Development

1. **Activate virtual environment**:
   ```bash
   cd /Users/brendansheedy/Projects/name-anagram-generator
   source venv/bin/activate
   ```

2. **Install Flask**:
   ```bash
   pip install flask flask-cors
   ```

3. **Run development server**:
   ```bash
   python app.py
   ```

4. **Access application**:
   - Open `http://localhost:5000` in your browser

## Deployment Options

### Option 1: Heroku Deployment

1. **Install Heroku CLI** and login:
   ```bash
   brew install heroku/brew/heroku
   heroku login
   ```

2. **Create Procfile**:
   ```
   web: gunicorn app:app
   ```

3. **Install Gunicorn**:
   ```bash
   pip install gunicorn
   ```

4. **Create app on Heroku**:
   ```bash
   heroku create your-app-name
   ```

5. **Deploy**:
   ```bash
   git push heroku main
   ```

### Option 2: Docker Deployment

1. **Create Dockerfile**:
   ```dockerfile
   FROM python:3.11-slim

   WORKDIR /app

   COPY requirements.txt .
   RUN pip install --no-cache-dir -r requirements.txt

   COPY . .

   EXPOSE 5000
   CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
   ```

2. **Build and run**:
   ```bash
   docker build -t anagram-generator .
   docker run -p 5000:5000 anagram-generator
   ```

### Option 3: AWS EC2 Deployment

1. **Connect to EC2 instance**:
   ```bash
   ssh -i your-key.pem ec2-user@your-instance-ip
   ```

2. **Install dependencies**:
   ```bash
   sudo yum update -y
   sudo yum install python3 python3-pip -y
   ```

3. **Clone repository and setup**:
   ```bash
   git clone your-repo-url
   cd name-anagram-generator
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt flask flask-cors gunicorn
   ```

4. **Run with Gunicorn**:
   ```bash
   gunicorn --bind 0.0.0.0:5000 --workers 4 app:app
   ```

5. **Setup Nginx reverse proxy**:
   ```bash
   sudo yum install nginx -y
   sudo systemctl start nginx
   ```

   Edit `/etc/nginx/conf.d/default.conf`:
   ```nginx
   server {
       listen 80;
       server_name your-domain.com;

       location / {
           proxy_pass http://localhost:5000;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
       }
   }
   ```

6. **Enable SSL with Let's Encrypt**:
   ```bash
   sudo yum install certbot python3-certbot-nginx -y
   sudo certbot --nginx -d your-domain.com
   ```

### Option 4: Digital Ocean App Platform

1. **Create GitHub repository**

2. **Connect to Digital Ocean App Platform**:
   - Go to digitalocean.com/apps
   - Connect your GitHub repo
   - Set build command: `pip install -r requirements.txt flask flask-cors`
   - Set run command: `gunicorn app:app`

3. **Deploy**:
   - Push to GitHub, Digital Ocean auto-deploys

## Performance Optimization

### Caching
```python
from flask_caching import Cache

cache = Cache(app, config={'CACHE_TYPE': 'simple'})

@app.route('/api/cached-data', methods=['GET'])
@cache.cached(timeout=3600)
def cached_endpoint():
    # This will be cached for 1 hour
    pass
```

### Load Balancing
If running multiple workers:
```bash
gunicorn --bind 0.0.0.0:5000 --workers 4 --worker-class sync app:app
```

### Database Caching
For production, consider caching anagram results:
```python
# Example: Cache successful anagram generations
from functools import lru_cache

@lru_cache(maxsize=1000)
def get_anagrams_cached(name):
    # Only called once per unique name
    return process_anagrams(name)
```

## Monitoring & Logging

### Application Logging
```python
import logging
from logging.handlers import RotatingFileHandler

if not app.debug:
    file_handler = RotatingFileHandler('app.log', maxBytes=10240, backupCount=10)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
    ))
    file_handler.setLevel(logging.INFO)
    app.logger.addHandler(file_handler)
```

### Error Tracking
Consider using Sentry for error tracking:
```python
import sentry_sdk
from sentry_sdk.integrations.flask import FlaskIntegration

sentry_sdk.init(
    dsn="your-sentry-dsn",
    integrations=[FlaskIntegration()],
    traces_sample_rate=0.1
)
```

## Security Considerations

1. **Environment Variables**:
   ```bash
   export FLASK_ENV=production
   export FLASK_SECRET_KEY=your-secret-key
   ```

2. **CORS Configuration**:
   ```python
   from flask_cors import CORS
   CORS(app, resources={r"/api/*": {"origins": ["yourdomain.com"]}})
   ```

3. **Rate Limiting**:
   ```python
   from flask_limiter import Limiter
   from flask_limiter.util import get_remote_address

   limiter = Limiter(app, key_func=get_remote_address)

   @app.route('/api/generate-anagrams', methods=['POST'])
   @limiter.limit("5 per minute")
   def generate_anagrams():
       pass
   ```

4. **Input Validation**:
   - Already implemented with name length checks
   - Consider adding character validation for injection prevention

## Troubleshooting

### High Memory Usage
- The T5 model uses significant memory (~2GB)
- Consider using a smaller model variant or quantization
- Set memory limits in deployment configuration

### Slow Anagram Generation
- Increase `BEAM_SIZE` for quality but slower results
- Decrease `SEARCH_TIME_LIMIT` for faster but fewer results
- Consider pre-computing common names

### API Timeouts
- Anagram generation can take 30-120 seconds
- Increase gunicorn timeout: `gunicorn --timeout 300 app:app`
- Consider implementing background jobs (Celery)

## Background Jobs with Celery

For production, use Celery for long-running tasks:

1. **Install Celery and Redis**:
   ```bash
   pip install celery redis
   redis-server
   ```

2. **Create tasks.py**:
   ```python
   from celery import Celery
   
   celery = Celery(app.name, broker='redis://localhost:6379')
   
   @celery.task
   def generate_anagrams_task(name):
       return process_anagrams(name)
   ```

3. **Update Flask routes**:
   ```python
   from tasks import generate_anagrams_task
   
   @app.route('/api/generate-anagrams', methods=['POST'])
   def generate_anagrams():
       task = generate_anagrams_task.delay(name)
       return {'task_id': task.id}
   
   @app.route('/api/task-status/<task_id>')
   def task_status(task_id):
       task = generate_anagrams_task.AsyncResult(task_id)
       return {'status': task.state, 'result': task.result}
   ```

## CI/CD Pipeline

### GitHub Actions Example

Create `.github/workflows/deploy.yml`:

```yaml
name: Deploy to Production

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      
      - name: Run tests
        run: |
          python -m pytest tests/
      
      - name: Deploy to Heroku
        uses: AkhileshNS/heroku-deploy@v3.12.12
        with:
          heroku_api_key: ${{ secrets.HEROKU_API_KEY }}
          heroku_app_name: "your-app-name"
          heroku_email: "your-email@example.com"
```

## Performance Benchmarks

Typical performance on modern hardware:

| Operation | Time |
|-----------|------|
| Page load | <100ms |
| Anagram generation | 30-120 seconds |
| Ranking anagrams | <5 seconds |
| Swipe card animation | <60ms |
| Letter shuffling | 800ms |

## Maintenance

### Regular Backups
- Implement database backups if storing user data
- Keep model files backed up

### Updates
- Monitor for PyTorch and Transformers updates
- Test updates in staging before production

### Monitoring Health
```bash
# Monitor CPU and memory
top -p $(pgrep -f 'gunicorn')

# Check logs
tail -f app.log
```

---

For more information, see README-WEB.md
