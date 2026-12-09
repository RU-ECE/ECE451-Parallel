# MPICH is installed with headers (libmpich-dev).
# Default mpicxx -> OpenMPI, which has no mpi.h on this machine.
CXX      = mpicxx.mpich
MPIRUN   = mpiexec.mpich
CXXFLAGS = -g -O2 -Wall
TARGET   = 00hellompi
SRC      = 00hellompi.cpp

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $<

run: $(TARGET)
	$(MPIRUN) -n 4 ./$(TARGET)

clean:
	rm -f $(TARGET)
