# Dockerfile (in backend/)

FROM cpu-only-base:latest

WORKDIR /app 

# Copy the source code
COPY . /app/

# Expose port 8000 for FastAPI
EXPOSE 8000

