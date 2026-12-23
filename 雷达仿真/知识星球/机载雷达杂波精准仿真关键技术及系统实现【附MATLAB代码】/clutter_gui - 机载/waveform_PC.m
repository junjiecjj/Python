 function [ st ] = waveform_PC( re_num,prf,tau,fs,B )
%WAVEFORM_PC 此处显示有关此函数的摘要
%   此处显示详细说明
% close all;clear all;clc;
% re_num=16;
%%%%%%%%%%%%%%% 产生雷达发射信号 %%%%%%%%%%%%%  
code=[1,1,1,1,1,-1,-1,1,1,-1,1,-1,1];    % 13位巴克码
PRT = 1/prf;
tao = tau*PRT;
% tao=5e-6;    % 脉冲宽度5us
% fs=274e6;     % 采样频率
% B=20e6;        % 调频信号调频带宽
t_tao=0:1/fs:tao-1/fs; % 调制信号，对于线性调频来说，调制信号就是时间序列
N=length(t_tao);
k=B/fs*2*pi/max(t_tao); % 调制灵敏度，也就是线性调频的步进系数
n=length(code);
pha=0;
s=zeros(1,n*N);
for i=1:re_num
    if(rem(i,n)==0)
        if(code(n)==1)
            pha=pi;
        else pha =0;
        end
    else
        if code(rem(i,n))==1
            pha=pi;
        else pha = 0;
        end
    end
    s=cos(k*cumsum(t_tao)+pha);
    st(i,:)=s;
end

% % t=0:1/fs:n*tao-1/fs;
% figure,subplot(2,1,1),plot(t_tao,s);
% xlabel('t(单位：S)'),title('混合调制信号（13为巴克码+线性调频）');
% s_fft_result=abs(fft(s));
% subplot(2,1,2),plot(t_tao,fftshift(abs(s_fft_result)));
% xlabel('频率(单位：Hz)'),title('码内信号频谱');
% % 
% % end

