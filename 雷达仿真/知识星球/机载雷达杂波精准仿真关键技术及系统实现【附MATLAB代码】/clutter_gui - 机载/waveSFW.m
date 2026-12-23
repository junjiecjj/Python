%-------------------------------------------------------
function [y] = waveSFW(PRF,tau,BandWidth,fs,step_t,re_num)
j = sqrt(-1);
PRT = 1/PRF;
tau0 = tau*PRT;
t = (0:1/fs:tau0) - tau0/2;
k = BandWidth/tau0;
for i=1:re_num
    y(i,:)=exp(j*pi*k*t.^2).*exp(j*2*pi*i*step_t.*t);
end