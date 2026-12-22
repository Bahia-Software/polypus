OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[2];
creg f[1];
if (f == 0) x q[0];
