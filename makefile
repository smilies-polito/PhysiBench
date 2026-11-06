
# This makefile helps to build the singularity container and launch it with the appropriate bindings.
# Versione del simulatore FISSATA: PhysiCell 1.14.2 (+2 commit, "revert back
# to 1.14.2 state"), 2025-01-31, che porta con se' PhysiBoSS 2.2.3 e la MaBoSS
# v2.5.6 scaricata da setup_libmaboss.py. Senza il checkout il clone prende
# master, e un build fatto in un altro momento potrebbe non essere lo stesso
# simulatore con cui e' stato generato il benchmark.
PHYSICELL_COMMIT := 69a23dbe7eaac4f41dc9548ad85072eff7921a03

src/bin/physiboss:
	cd src/bin && \
	mkdir physiboss && cd physiboss && \
	git clone https://github.com/MathCancer/PhysiCell.git && \
	git -C PhysiCell checkout --quiet $(PHYSICELL_COMMIT) && \
	cp -r ../PhysiBench PhysiCell/sample_projects_intracellular/boolean/ && \
	cp ../PhysiBench/Makefile-backup PhysiCell/Makefile && \
	cp ../PhysiBench/config/PhysiCell_settings.xml PhysiCell/config/PhysiCell_settings.xml

# This rule compiler physiboss outside the singularity container
build_physiboss: src/bin/physiboss
	cd PhysiCell/ && make PhysiBench && make

container.sif: src/bin/physiboss
	cd singularity && singularity build --fakeroot ../container.sif container.def

# Container per l'HPC: stesso PhysiCell, senza conda/mamba (sui nodi il worker
# usa il python3 di sistema) e con pctk per il post-processing dell'estrazione.
remote_container.sif: src/bin/physiboss
	cd hpc_setup_helper && singularity build --fakeroot ../remote_container.sif remote_container.def

launch_container: container.sif
	mkdir -p src/bin/physiboss/PhysiCell/output && \
	singularity shell -B src/bin/physiboss/PhysiCell/config/:/virtualconfig \
	-B src/bin/physiboss/PhysiCell/output/:/virtualoutput \
	-B ${PWD}:${PWD} container.sif
