.PHONY: help app app-doctor backend backend-asr desktop desktop-install desktop-lint desktop-format desktop-format-check desktop-check

START_BACKEND := ./scripts/start_backend.sh
START_FUNYI := ./scripts/start_funyi.sh
DESKTOP_PNPM := cd desktop && corepack pnpm

help:
	@printf '%s\n' \
	  'Targets:' \
	  '  make app                Start backend and macOS desktop together' \
	  '  make app-doctor         Check source desktop prerequisites' \
	  '  make backend            Start the default backend profile' \
	  '  make backend-asr        Start ASR plus aligner, without translation' \
	  '  make desktop            Start the desktop client' \
	  '  make desktop-install    Install desktop dependencies' \
	  '  make desktop-lint       Run desktop lint gates' \
	  '  make desktop-format     Format desktop code' \
	  '  make desktop-check      Run desktop lint, format, type, and test gates'

app:
	$(START_FUNYI)

app-doctor:
	$(START_FUNYI) --doctor

backend:
	$(START_BACKEND)

backend-asr:
	$(START_BACKEND) --no-translation

desktop:
	$(DESKTOP_PNPM) run dev

desktop-install:
	$(DESKTOP_PNPM) install

desktop-lint:
	$(DESKTOP_PNPM) run lint

desktop-format:
	$(DESKTOP_PNPM) run format

desktop-format-check:
	$(DESKTOP_PNPM) run format:check

desktop-check:
	$(DESKTOP_PNPM) run check
