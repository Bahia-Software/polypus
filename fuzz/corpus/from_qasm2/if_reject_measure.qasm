OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg c[2];
creg f[1];
if (f == 1) measure q[0] -> f[0];
