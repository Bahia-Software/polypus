OPENQASM 2.0;
include "qelib1.inc";
gate flip a { x a; }
qreg q[3];
creg b[2];
creg f[1];
h q[0];
measure q[0] -> f[0];
measure q[1] -> b[1];
if (f == 1) x q;
if (f == 1) rz(pi/2) q[2];
if (f == 1) flip q[1];
if (f == 1) cx q[0],q[2];
