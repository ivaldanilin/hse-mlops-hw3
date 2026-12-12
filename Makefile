PYTHON ?= python3
CONFIG ?= baseline
CONCURRENCY ?= 4

.PHONY: up health seed test eval load demo gate release rollback down clean
up:
	docker compose up -d --build --wait --wait-timeout 600
health:
	$(PYTHON) tools/client.py health
seed:
	docker compose exec -T api python -m app.seed
test:
	docker compose run --rm --no-deps api pytest -q
eval:
	$(PYTHON) tools/evaluate.py --config $(CONFIG)
load:
	$(PYTHON) tools/load.py --config $(CONFIG) --concurrency $(CONCURRENCY)
demo:
	$(PYTHON) tools/demo.py
gate: test
	$(PYTHON) tools/gate.py
release: test
	$(PYTHON) tools/gate.py --deploy
rollback:
	$(PYTHON) tools/client.py deploy baseline
down:
	docker compose down
clean:
	docker compose down -v --remove-orphans
