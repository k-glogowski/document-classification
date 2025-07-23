model:
	cp ../ml_pipelines/data/06_models/model.pt src/web_app/resources/model.pt

model_windows:
	copy ..\ml_pipelines\data\06_models\model.pt src\web_app\resources\model.pt

docker:
	docker compose -f src/deploy/docker/docker-compose.yaml up --build

docker_clean_up:
	docker compose -f src/deploy/docker/docker-compose.yaml down --rmi all --volumes --remove-orphans

kubernetes:
	cd ../.. && \
	docker build -t web_app:v1 -f projects/web_app/src/deploy/docker/Dockerfile .
	cd ../.. && \
	docker build -t valkey-custom:v1 -f projects/web_app/src/deploy/docker/Dockerfile-valkey .
	kubectl apply -f src/deploy/k8s/namespace.yaml
	kubectl apply -f src/deploy/k8s/clamav.yaml
	kubectl apply -f src/deploy/k8s/valkey.yaml
	kubectl apply -f src/deploy/k8s/deployment.yaml
	kubectl apply -f src/deploy/k8s/service.yaml
	kubectl apply -f src/deploy/k8s/virtual-service.yaml
	kubectl apply -f src/deploy/k8s/horizontal-pod-autoscaler.yaml
	kubectl apply -f src/deploy/k8s/gateway.yaml

kubernetes_clean_up:
	docker rmi web_app:v1
	docker rmi valkey-custom:v1
	kubectl delete -f src/deploy/k8s/gateway.yaml
	kubectl delete -f src/deploy/k8s/horizontal-pod-autoscaler.yaml
	kubectl delete -f src/deploy/k8s/virtual-service.yaml
	kubectl delete -f src/deploy/k8s/service.yaml
	kubectl delete -f src/deploy/k8s/deployment.yaml
	kubectl delete -f src/deploy/k8s/valkey.yaml
	kubectl delete -f src/deploy/k8s/clamav.yaml
	kubectl delete -f src/deploy/k8s/namespace.yaml
