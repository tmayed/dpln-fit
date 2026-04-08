#############################################################

.PHONY: default

#############################################################

APP = dpln_fit

#############################################################

default:
	@echo "must specify a command"

#############################################################

push:
	git add .
	git commit -m "$(m)"
	git push -u origin $(b)

git_rm_cached:
	git ls-files -ci --exclude-standard | git rm --cached -r --pathspec-from-file=-

#############################################################

clean:
	rm -rf *.egg-info
	rm -rf __pycache__
	rm -rf venv
	rm -rf .venv
	rm -rf poetry.lock

install:
	poetry install

install_dev:
	poetry install --with dev

#############################################################

pylint:
	poetry run pylint $(APP)

black:
	poetry run black $(APP)

isort:
	poetry run isort $(APP)

pep8:
	poetry run autopep8 --in-place --recursive $(APP)

flake8:
	poetry run flake8 $(APP)

bandit:
	poetry run bandit -r $(APP)

#############################################################

dpln:
	poetry run python $(APP)/dpln_fit1.py

#############################################################
