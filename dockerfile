# Use official Python image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy source code
COPY ml_service.py ./

# Install dependencies
RUN pip install --no-cache-dir flask flask-cors numpy pandas scikit-learn joblib

# Expose Flask default port
EXPOSE 5000

# Run the service
CMD ["python", "ml_service.py"]