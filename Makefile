# Face Recognition Application Makefile
# Simplified commands for building and running the application

.PHONY: help build run dev clean logs stop test compose-up compose-down

# Default target
help:
	@echo "Available commands:"
	@echo "  build       - Build the Docker image"
	@echo "  run         - Run the application in Docker"
	@echo "  compose-up  - Start with docker-compose (recommended)"
	@echo "  compose-down- Stop docker-compose services"
	@echo "  dev         - Run locally for development"
	@echo "  clean       - Clean up Docker images and containers"
	@echo "  logs        - Show application logs"
	@echo "  stop        - Stop running containers"
	@echo "  test        - Run basic health check"

# Build the Docker image
build:
	@echo "Building Docker image..."
	docker build -t kelompok5-face-recognition .

# Run with docker-compose (recommended)
compose-up:
	@echo "Starting application with docker-compose..."
	docker-compose up --build

# Run with docker-compose in background
compose-up-d:
	@echo "Starting application with docker-compose (detached)..."
	docker-compose up --build -d

# Stop docker-compose services
compose-down:
	@echo "Stopping docker-compose services..."
	docker-compose down

# Run the application in Docker (direct)
run:
	@echo "Starting application in Docker..."
	docker run -p 7860:7860 --name face-recognition-app kelompok5-face-recognition

# Run locally for development (requires local Python environment)
dev:
	@echo "Starting application locally..."
	python app.py

# Clean up Docker resources
clean:
	@echo "Cleaning up Docker resources..."
	docker-compose down 2>/dev/null || true
	docker stop face-recognition-app 2>/dev/null || true
	docker rm face-recognition-app 2>/dev/null || true
	docker rmi kelompok5-face-recognition 2>/dev/null || true
	docker system prune -f

# Show application logs
logs:
	docker-compose logs -f

# Stop running containers
stop:
	@echo "Stopping application..."
	docker-compose down 2>/dev/null || docker stop face-recognition-app 2>/dev/null || true

# Basic health check
test:
	@echo "Testing application health..."
	@sleep 3
	curl -f http://localhost:7860/health || echo "Application not responding on port 7860"