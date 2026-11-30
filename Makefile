PORT ?= 8765
PIDFILE := .server.pid

.PHONY: serve stop status

# Reuses a running server instead of starting another on the same port.
serve:
	@if [ -f $(PIDFILE) ] && kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
		echo "Already running at http://localhost:$(PORT) (pid $$(cat $(PIDFILE)))"; \
	elif lsof -ti tcp:$(PORT) >/dev/null 2>&1; then \
		echo "Port $(PORT) is in use by another process"; exit 1; \
	else \
		nohup python3 -m http.server $(PORT) --bind 127.0.0.1 >/dev/null 2>&1 & echo $$! > $(PIDFILE); \
		echo "Serving at http://localhost:$(PORT) (pid $$(cat $(PIDFILE)))"; \
	fi

stop:
	@if [ -f $(PIDFILE) ] && kill $$(cat $(PIDFILE)) 2>/dev/null; then \
		echo "Stopped"; \
	else \
		echo "Not running"; \
	fi; rm -f $(PIDFILE)

status:
	@if [ -f $(PIDFILE) ] && kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
		echo "Running at http://localhost:$(PORT) (pid $$(cat $(PIDFILE)))"; \
	else \
		echo "Not running"; \
	fi
