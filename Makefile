PORT ?= 8765
PIDFILE := .server.pid
BLENDER ?= /Applications/Blender.app/Contents/MacOS/Blender

.PHONY: help serve stop status addon

.DEFAULT_GOAL := help

help: ## Show this help
	@awk 'BEGIN {FS = ":.*## "} /^[a-z]+:.*## / {printf "  make %-8s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# Reuses a running server instead of starting another on the same port.
serve: ## Start the local server (PORT=8765)
	@if [ -f $(PIDFILE) ] && kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
		echo "Already running at http://localhost:$(PORT) (pid $$(cat $(PIDFILE)))"; \
	elif lsof -ti tcp:$(PORT) >/dev/null 2>&1; then \
		echo "Port $(PORT) is in use by another process"; exit 1; \
	else \
		nohup python3 -m http.server $(PORT) --bind 127.0.0.1 >/dev/null 2>&1 & echo $$! > $(PIDFILE); \
		echo "Serving at http://localhost:$(PORT) (pid $$(cat $(PIDFILE)))"; \
	fi

stop: ## Stop the local server
	@if [ -f $(PIDFILE) ] && kill $$(cat $(PIDFILE)) 2>/dev/null; then \
		echo "Stopped"; \
	else \
		echo "Not running"; \
	fi; rm -f $(PIDFILE)

status: ## Show whether the server is running
	@if [ -f $(PIDFILE) ] && kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
		echo "Running at http://localhost:$(PORT) (pid $$(cat $(PIDFILE)))"; \
	else \
		echo "Not running"; \
	fi

addon: ## Build the Blender add-on into dist/ (BLENDER=path/to/blender)
	@mkdir -p dist && "$(BLENDER)" --factory-startup --command extension build --source-dir addon/crosshatch --output-dir dist
