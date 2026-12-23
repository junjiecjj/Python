theta=-180:0.5:180;
phi=-180:0.5:180;
theta=theta*pi/180;
phi=phi*pi/180;
theta_0=5*pi/180;
phi_0=5*pi/180;
theta0=0;
phi0=0;
F1 = sin(2*pi/theta_0*(theta-theta0+eps))./(2*pi/theta_0*(theta-theta0+eps));
F2 = sin(2*pi/phi_0*(phi-phi0+eps))./(2*pi/phi_0*(phi-phi0+eps));
beam_form = abs(F2.'*F1);               % 单向工作时的天线方向图
save -v7.3 beam_form.mat beam_form