Write-Host "Starting Docker Containers (MLflow, Airflow, AutoML App)..."
docker compose up -d --build
Write-Host "Containers started!"

Write-Host "Waiting for services to initialize (15 seconds)..."
Start-Sleep -Seconds 15

Write-Host "Opening Dashboards..."
Start-Process "http://localhost:5000"
Start-Process "http://localhost:8080"
Start-Process "http://localhost:5001"

Write-Host "Done! Use 'docker compose logs -f' to see running logs."
Write-Host "To stop: 'docker compose down'"