function clutterdate=clutter_generate(Rmin,Rmax, radar_time,radar_x,radar_y,radar_z,A,B,C,D,p,q,clutter_x,clutter_y,clutter_z,start_time,end_time,c_velocity,dis_step,azi_step,theta_0,phi_0,frequence0,prf,fs,BandWidth,pulse_width,clasify,f3db,radar_Lr,Radar_P)

%%%%%%%%%%%%%%%%%%杂波模拟主程序%%%%%%%%%%%%%%%%%%
%%全局变量声明

global sst;
global distribute_array;
global re_num;
global dis_num_L;
global clutterdate;
clutterdate=[];%杂波矩阵
%%
%%部分全局变量预处理
% j=sqrt(-1);
c=3e8;                        %光速
lambda = c/frequence0;        %雷达信号波长
re_num=round((radar_time(2)-radar_time(1))*prf);%%相干处理脉冲数
start_radar_time=(start_time-radar_time(1))/(radar_time(2)-radar_time(1))+1;
end_radar_time=(end_time-radar_time(1))/(radar_time(2)-radar_time(1))+1;
% azi_num=2*pi/azi_step;%%方位门个数

Ru = c/(2*prf);             %最大不模糊距离
%%
%%雷达信号输入
switch clasify(1)
        case 1
            for i=1:re_num
            st(i,:)= waveform_LMF(prf,pulse_width,BandWidth,fs);
            end
            sst=st;
            clear st;
        otherwise
end
%  figure();
% subplot(2,1,1);plot(real(sst(1,:)));
% subplot(2,1,2);plot(imag(sst(1,:)));
% y = fftshift(fft(sst(1,:)));
% figure();plot(abs(y));
% hold on
% y1= fftshift(fft(sst(2,:)));
% plot(abs(y1));
% hold on
% y2= fftshift(fft(sst(3,:)));
% plot(abs(y2));
 %%
%%杂波数据生成(分布模型)
for l=start_radar_time:end_radar_time
    
    x = linspace(radar_x(l),radar_x(l+1),re_num);
    y = linspace(radar_y(l),radar_y(l+1),re_num);
    z = linspace(radar_z(l),radar_z(l+1),re_num);
    Va = [radar_x(l+1)-radar_x(l),radar_y(l+1)-radar_y(l),radar_z(l+1)-radar_z(l)]/(radar_time(l+1)-radar_time(l)); % 载机速度矢量
    switch clasify(2)
          case 1%%地杂波
             reflect_patch = Reflect_ground_distribute_orbit(radar_time,Rmin,Rmax,l,f3db,p,q,Va,x,y,z,clutter_x,clutter_y,clutter_z,A,B,C,D,Ru,prf, lambda, re_num,dis_step,azi_step,c_velocity,distribute_array,clasify,theta_0,phi_0,frequence0,radar_Lr,Radar_P);
          case 2%%海杂波
             reflect_patch = Reflect_sea_distribute_orbit(radar_time,Rmin,Rmax,l,f3db,p,q,Va,x,y,z,clutter_x,clutter_y,clutter_z,Ru,prf, lambda,re_num, dis_step,azi_step,c_velocity,distribute_array,clasify,theta_0,phi_0,radar_Lr,Radar_P);
         otherwise
    end
           clear distribute_array；

%     patch = sum(reflect_patch,4);
%     patch = sum(patch,3);

    %%
    
    dis_num_L=size(reflect_patch,2);
    % ********** 杂波回波数据生成 ************
    time_y= zeros(re_num,size(sst,2)+size(reflect_patch,2)-1);
    for i = 1 : re_num
        time_y(i,:) = conv(reflect_patch(i, :),sst(i,:));%i+1
    end
  
    clutterdate=cat(1,clutterdate,time_y);
%     clear time_y;
end
% %%%%%%%%%%%%%%%%%%%
% figure(1);
%  mesh((abs(reflect_patch)));axis tight;xlabel('距离');  ylabel('脉冲');zlabel('杂波功率（dB）'); title('杂波距离脉冲图')
% figure(2);
%  mesh((abs(time_y)));axis tight;xlabel('距离');  ylabel('脉冲');zlabel('杂波功率（dB）'); title('杂波距离脉冲图')
%  clear yy;
%  for i = 1 : size(time_y,2)
%      yy(:,i) = fftshift(fft(time_y(:,i)));
%  end
%  figure(3); 
%  mesh((abs(yy))); axis tight;xlabel('距离'); ylabel('脉冲多普勒');title('时域处理的杂波')
% 
%  % 
% %%杂波回拨距离数据脉压%%
% %%%%%%%%%%%%%%%%%%%%%%%%
% K=re_num;
% L=size(reflect_patch,2);
% st_small = sst;
% time_out = time_y;
% % len_num = max(length(st_small),size(time_out,2));
% % MM = 2.^(nextpow2(len_num));
%  for i = 1 : K
% %      st_small_fft = fft(st_small(i,:),MM);
% %      temp1 = time_out(i, : );
% %      time_out_fft(i, : ) = fft(temp1,MM);
% %      time_out_ifft_press(i, : ) = ifft((time_out_fft(i, : )  .* conj(st_small_fft)),MM);
%  time_out_ifft_press(i, : )=conv(time_out(i,:),conj(st_small(i,:)));
%  end
%  time_out = time_out_ifft_press(: ,size(st_small,2) : size(time_y,2));
%  figure(4); 
%  mesh((abs(time_out))); axis tight;xlabel('距离'); ylabel('脉冲多普勒');title('时域处理的杂波')
% % 
%  for i = 1 : size(time_out,2)
%      yy(:,i) = fftshift(fft(time_out(:,i)));
%  end
%  figure(3); 
%  mesh((abs(yy))); axis tight;xlabel('距离'); ylabel('脉冲多普勒');title('时域处理的杂波')

%%%%-----------------------------------------------------------%%%%%%%%%%%%
% num = 100;
% figure();
% if clasify(6) == 1
%     sigmac = 1.2;
%     xaxis1 = linspace(0,4*sigmac,num);
%     th_val = (xaxis1./sigmac.^2).*exp(-xaxis1.^2./(2*sigmac.^2));% 概率密度函数理论值
%      plot(xaxis1/max(xaxis1),th_val/max(th_val));axis tight; xlabel('幅度'); ylabel('概率');title('瑞利概率密度函数');
% elseif clasify(6) == 2
%     if(clasify(2)==2&&clasify(4)>2)
%         sigmac=1.6;
%     else if(clasify(2)==3)
%     sigmac = 0.6;
%         else
%             sigmac=1.2;
%         end
%     end
%     muc =2;                       % 中位值
%     xaxis1 = linspace(0,exp(3.2)*muc,num);
%     th_val = lognpdf(xaxis1,log(muc),sigmac);
%      plot(xaxis1/max(xaxis1),th_val/max(th_val));axis tight; xlabel('幅度'); ylabel('概率');title('对数概率密度函数');
%  elseif clasify(6) == 3
%     sigmac = 1.5;
%     q = 2.2;                             % 尺度形状参数
%     xaxis1 = linspace(0,4*q,num);
%     th_val = sigmac*(xaxis1.^(sigmac-1)).*exp(-(xaxis1/q).^sigmac)./(q.^sigmac);% 概率密度函数理论值
%     plot(xaxis1/max(xaxis1),th_val/max(th_val));axis tight; xlabel('幅度'); ylabel('概率');title('韦伯概率密度函数');
% else
%     xaxis1 = linspace(0 ,4.2,num);
%     sigmac = 2;
%     alpha = 0.7071;                            % 尺度形状参数
%     th_val = 2*((xaxis1./(2*alpha)).^sigmac).*besselk((sigmac-1),xaxis1/alpha)./(alpha*gamma(sigmac));% 概率密度函数理论值
%    plot(xaxis1/max(xaxis1),th_val/max(th_val));axis tight; xlabel('幅度'); ylabel('概率');title('K概率密度函数');
% end
% %%
% time_out=reshape(reflect_patch(1,:),1,[]);
% %%%%------------------求概率密度函数的参数(用于验证)-------------------------
% 
%     maxdat= max(abs(time_out));
%     mindat = min(abs(time_out));
%     x_partition = (maxdat-mindat)/num;
%     NN = hist(abs(time_out),num);
%     xpdf2= num*NN/(sum(NN)*(maxdat-mindat));    % 用直方图估计的概率密度函数
%     xaxis2 = (mindat : (maxdat-mindat)/num : maxdat-((maxdat-mindat)/num));
% 
% 
%  
%  hold on;
%  plot(xaxis2/max(xaxis2),xpdf2/(max(xpdf2)),':r'); axis tight;   
% legend('理论幅度分布概率密度曲线','仿真概率密度曲线');          % 作出仿真结果的概率密度函数曲线
% 
% %%
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% %%%%%%%绘制谱曲线%%%%%%%%%%%%%%
% %%%%-----------------------------------------------------------%%%%%%%%%%%%
% sigmaf=f3db/2.354;          % 多普勒频率
% a = 2*(sqrt(log(2)));
% signal = time_out;
% %%%%-----------------用Burg法估计功率谱密度---------------------------------
% figure();
% M = 1024;
%     signal = signal-mean(signal);                % 求功率谱密度，先去掉直流分量
%     psd_dat = pburg(signal,16,M,2000);
%     psd_dat= fftshift(psd_dat/(max(abs(psd_dat))));       % 归一化处理
% 
% freqx = ceil(-0.5*M):ceil(0.5*M) - 1;
% freqx = freqx .*1000 ./ M;
% plot(freqx,psd_dat);title('杂波频谱');xlabel('频率/Hz');ylabel('功率谱密度');
% %%%%----------------作出理想高斯谱曲线--------------------------------------
% switch clasify(7)
%     case 1
%            powerf=exp(-(freqx).^2/(2*sigmaf.^2)); %理论功率谱密度
%     case 2 
%             powerf=1./(1+((freqx)./f3db).^2);%理论功率谱密度
%     case 3 
%             powerf=1./(1+(abs(freqx))./f3db).^3;   %理论功率谱密度
% end
% hold on;plot(freqx,powerf,':r');
% legend('仿真谱曲线','理论谱曲线');