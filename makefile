
# This makefile helps to build the singularity container and launch it with the appropriate bindings.
# Version of the simulator PINNED: PhysiCell 1.14.2 (+2 commits, "revert back
# to 1.14.2 state"), 2025-01-31, which brings PhysiBoSS 2.2.3 and the MaBoSS
# v2.5.6 downloaded by setup_libmaboss.py. Without the checkout the clone takes
# master, and a build made at another time might not be the same
# simulator with which the benchmark was generated.
PHYSICELL_COMMIT := 69a23dbe7eaac4f41dc9548ad85072eff7921a03

src/bin/physiboss:
	cd src/bin && \
	mkdir physiboss && cd physiboss && \
	git clone https://github.com/MathCancer/PhysiCell.git && \
	git -C PhysiCell checkout --quiet $(PHYSICELL_COMMIT) && \
	cp -r ../PhysiBench PhysiCell/sample_projects_intracellular/boolean/ && \
	cp ../PhysiBench/Makefile-backup PhysiCell/Makefile && \
	cp -r ../PhysiBench/config/* PhysiCell/config/

# This rule compiler physiboss outside the singularity container
build_physiboss: src/bin/physiboss
	cd PhysiCell/ && make PhysiBench && make

container.sif: src/bin/physiboss
	cd singularity && singularity build --fakeroot ../container.sif container.def

# Container for the HPC: same PhysiCell, without conda/mamba (on the nodes the worker
# uses the system python3) and with pctk for the post-processing of the extraction.
remote_container.sif: src/bin/physiboss
	cd hpc_setup_helper && singularity build --fakeroot ../remote_container.sif remote_container.def

launch_container: container.sif
	mkdir -p src/bin/physiboss/PhysiCell/output && \
	singularity shell -B src/bin/physiboss/PhysiCell/config/:/virtualconfig \
	-B src/bin/physiboss/PhysiCell/output/:/virtualoutput \
	-B ${PWD}:${PWD} container.sif
