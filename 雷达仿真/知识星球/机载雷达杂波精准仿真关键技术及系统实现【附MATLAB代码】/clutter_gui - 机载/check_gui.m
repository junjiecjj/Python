function varargout = check_gui(varargin)
gui_Singleton = 1;
gui_State = struct('gui_Name',       mfilename, ...
                   'gui_Singleton',  gui_Singleton, ...
                   'gui_OpeningFcn', @check_gui_OpeningFcn, ...
                   'gui_OutputFcn',  @check_gui_OutputFcn, ...
                   'gui_LayoutFcn',  [] , ...
                   'gui_Callback',   []);
if nargin && ischar(varargin{1})
    gui_State.gui_Callback = str2func(varargin{1});
end
if nargout
    [varargout{1:nargout}] = gui_mainfcn(gui_State, varargin{:});
else
    gui_mainfcn(gui_State, varargin{:});
end
function check_gui_OpeningFcn(hObject, eventdata, handles, varargin)
handles.output = hObject;
%%验证杂波正确性//这里对于分布模型的验证只针对于基于分布模型模拟杂波
axes(handles.axes1);cla;
axes(handles.axes2);cla;
axes(handles.axes3);cla;
axes(handles.axes4);cla;
axes(handles.axes5);cla;
axes(handles.axes6);cla;
global distribute_array;
global clutterdate;
global sst;
% global theta0;
% global phi0;
% global theta_0;
% global phi_0;
% global beamform_flag;
% global beam_form_f;
global re_num;
global f3db;
global clasify;

global prf;
global frequence0;
global p;
global q;
global dis_num_L;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
c=3e8;
j=sqrt(-1);
lambda=c/frequence0;
axes(handles.axes1);

distribute_array=reshape(distribute_array,1,[]);
plot(abs(distribute_array(1:2000)));
  axis tight;
  title('杂波起伏特性');
  xlabel('散射点')
  ylabel('幅度')

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
 M=1024;
 freqx = -ceil(0.5*M):ceil(0.5*M) - 1;
 freqxq = -ceil(0.25*M):ceil(0.25*M) ;
 freqx = freqx .*1000 ./ M;

 sigmaf=f3db/2.354;
 distribute_array=reshape(distribute_array,1,[]);
 switch clasify(5) 
    case  1%瑞利
        switch clasify(6)
            case 1  %高斯    
                 ydata=distribute_array;
                 sigmac=p;
                 fudu=abs(ydata);  %得到杂波序列的幅度
                 fudu_2= [0:0.1:7];
                 yi=hist(fudu,fudu_2);%得到直方图
                 xxx=0:0.1:7;
                 yyy=yi/max(yi);
                 p1=xxx/(sigmac^2);
                 p2=exp(-((xxx).^2/(2*sigmac^2)));
                 pA=p1.*p2;         %幅度理论值
                 pA=pA/max(pA);     %幅度归一化
                 signal=ydata; 
                 signal = signal-mean(signal);                % 求功率谱密度，先去掉直流分量
%                   psd_dat = pburg(signal,32,M,2000);
%                   psd_dat= fftshift(psd_dat/(max(abs(psd_dat))));       % 归一化处理
      %              [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                   [psd_dat, fc] = periodogram(signal, [], M, 1000);
                   psd_dt = fc(2) - fc(1);
                    psd_dat=psd_dat/(max(psd_dat));
                    powerf=exp(-(freqx).^2/(2*sigmaf.^2)); %理论功率谱密度
            case 2  % 柯西
                 ydata=distribute_array;
                 sigmac=p;
                 fudu=abs(ydata);  %得到杂波序列的幅度
                 fudu_2=[0:0.1:7];
                 yi=hist(fudu,fudu_2);%得到直方图
                 xxx=0:0.1:7;
                 yyy=yi/max(yi);
                 p1=xxx/(sigmac^2);
                 p2=exp(-(xxx.^2/(2*sigmac^2)));
                 pA=p1.*p2;  %幅度理论值
                 pA=pA/max(pA);
                 signal=ydata;
                 signal=signal-mean(signal);
                   [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                    psd_dat=psd_dat/(max(psd_dat));       % 归一化处理
                 powerf=1./(1+((freqx)./f3db).^2);%理论功率谱密度
            case 3  %立方
                ydata=distribute_array;
                 sigmac=p;
                 fudu=abs(ydata);  %得到杂波序列的幅度
                 fudu_2=[0:0.1:7];
                 yi=hist(fudu,fudu_2);%得到直方图
                 xxx=0:0.1:7;
                 p1=xxx/(sigmac^2);
                 p2=exp(-(xxx.^2/(2*sigmac^2)));
                 pA=p1.*p2;  %幅度理论值
                 pA=pA/max(pA); 
                 yyy=yi/max(yi);
                 signal=ydata;
                 signal=signal-mean(signal);
                   [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                    psd_dat=psd_dat/(max(psd_dat));       % 归一化处理
                  powerf=1./(1+abs((freqx./f3db).^3));   %理论功率谱密度

        end
    case  2%对数
        switch clasify(6)
            case 1 %高斯
%                 if(clasify(2)==1)
%                  sigmac = 1.2;  
%                 else if(clasify(2)==2)
%                          if (clasify(3) > 2)
%                             sigmac = 1.6;                     % 海杂波的对数分布形状参数
%                          else 
%                             sigmac = 0.6;
%                          end
%                     else if (clasify(2)==3)
%                             sigmac = 0.6;
% 
%                         end
%                     end 
%                  end
                 sigmac=p;
                 ydata=distribute_array;
                 muc =q;                
                 num=100;   %求实际概率密度  
                 maxdat=max(abs(ydata));
                 mindat=min(abs(ydata)); 
                 yi=hist(abs(ydata),num);
                 %yyy=yi./(max(yi));
                 yyy=num*yi/((sum(yi))*(maxdat-mindat));%%%%这个有用么？没有改变比例关系，后面有 yyy=yyy./max(yyy)，所以这条语句其实不起作用
                 xxx=mindat:(maxdat-mindat)/num:maxdat-(maxdat-mindat)/num;
                 %理论值
                 %pA=lognpdf(xxx,log(muc),sigmac);  
                 pA=lognpdf(xxx,muc,sigmac);  
                 pA=pA./max(pA); 
                 yyy=yyy./max(yyy); %%%% 改
                 xx_dushu=linspace(0,50,length(yyy));
                 signal=ydata;
                 signal=signal-mean(signal);
                   %[psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                  % psd_dat=psd_dat/(max(psd_dat));      % 归一化处理 
                    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                      psd_dat = pburg(signal,32,M,2000);
                     psd_dat= fftshift(psd_dat/(max(abs(psd_dat))));       % 归一化处理

                    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                  powerf=exp(-(freqx).^2/(2*sigmaf.^2));%理论功率谱密度
            case 2 %柯西
%                 if(clasify(2)==1)
%                  sigmac = 1.2;  
%                 else if(clasify(2)==2)
%                          if (clasify(3) > 2)
%                             sigmac = 1.6;                     % 海杂波的对数分布形状参数
%                          else 
%                             sigmac = 0.6;
%                          end
%                     else if (clasify(2)==3)
%                             sigmac = 0.6;
% 
%                         end
%                     end
%                  end
                 sigmac=p;
                 ydata=distribute_array ;
                 num=100;%求实际概率密度 
                 maxdat=max(abs(ydata));
                 mindat=min(abs(ydata)); 
                 yi=hist(abs(ydata),num);
                 yyy=num*yi/((sum(yi))*(maxdat-mindat));
                 xxx=mindat:(maxdat-mindat)/num:maxdat-(maxdat-mindat)/num;
                 muc = q;     
                 pA=lognpdf(xxx,muc,sigmac); 
                 yyy=yyy/max(yyy);%估计值
                 pA=pA/max(pA);
                 signal=ydata;
                 signal=signal-mean(signal);
%                    [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
%                     psd_dat=psd_dat/(max(psd_dat));       % 归一化处理
                    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                      psd_dat = pburg(signal,32,M,2000);
                     psd_dat= fftshift(psd_dat/(max(abs(psd_dat))));       % 归一化处理

                    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                 powerf=1./(1+((freqx)./f3db).^2);   %理论功率谱密度
            case 3  %立方
%                 if(clasify(2)==1)
%                  sigmac = 1.2;  
%                 else if(clasify(2)==2)
%                          if (clasify(3) > 2)
%                             sigmac = 1.6;                     % 海杂波的对数分布形状参数
%                          else 
%                             sigmac = 0.6;
%                          end
%                     else if (clasify(2)==3)
%                             sigmac = 0.6;
% 
%                         end
%                     end
%                  end
                 sigmac=p;
                 ydata=distribute_array ;
                 num=100;%求实际概率密度  
                 maxdat=max(abs(ydata));
                 mindat=min(abs(ydata)); 
                 yi=hist(abs(ydata),num);
                 yyy=num*yi/((sum(yi))*(maxdat-mindat)); 
                 xxx=mindat:(maxdat-mindat)/num:maxdat-(maxdat-mindat)/num;
                 muc = q;     
                 pA=lognpdf(xxx,muc,sigmac); 
                 yyy=yyy/max(yyy);%估计值
                 pA=pA/max(pA);
                 signal=ydata;
                 signal=signal-mean(signal);
%                    [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
%                     psd_dat=psd_dat/(max(psd_dat));     % 归一化处理
                     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                     psd_dat = pburg(signal,32,M,2000);
                     psd_dat= fftshift(psd_dat/(max(abs(psd_dat))));       % 归一化处理

                    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                 powerf=1./(1+(abs(freqx)./f3db).^3);    %理论功率谱密度
        end     
    case  3%韦伯尔
        switch clasify(6)
            case 1 %高斯
                   ydata=distribute_array;                 
                    num=100;    %求实际概率密度  
                 maxdat=max(abs(ydata));
                 mindat=min(abs(ydata)); 
                 yi=hist(abs(ydata),num);
                 yyy=num*yi/((sum(yi))*(maxdat-mindat));
                    xxx=mindat:(maxdat-mindat)/num:maxdat-(maxdat-mindat)/num;
                    pA=p*(xxx.^(p-1)).*exp(-(xxx/q).^p)./(q.^p);
                   pA=pA/max(pA); 
                   yyy=yyy/max(yyy);      
                 signal=ydata;
                 signal=signal-mean(signal);
                   [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                    psd_dat=psd_dat/(max(psd_dat));      % 归一化处理
                 powerf=exp(-(freqx).^2/(2*sigmaf.^2));%理论 功率谱密度
            case 2 %柯西
                 ydata=distribute_array;                 
                  num=100;    %求实际概率密度  
                 maxdat=max(abs(ydata));
                 mindat=min(abs(ydata)); 
                 yi=hist(abs(ydata),num);
                 yyy=num*yi/((sum(yi))*(maxdat-mindat));
                  xxx=mindat:(maxdat-mindat)/num:maxdat-(maxdat-mindat)/num;
                      pA=p*(xxx.^(p-1)).*exp(-(xxx/q).^p)./(q.^p);
                    pA=pA/max(pA); 
                 yyy=yyy/max(yyy); 
                 signal=ydata;
                 signal=signal-mean(signal);
                   [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                    psd_dat=psd_dat/(max(psd_dat));     % 归一化处理
                 powerf=1./(1+((freqx)./f3db).^2);   %理论功率谱密度
            case 3  %立方
                ydata=distribute_array;              
                    num=100;    %求实际概率密度  
                 maxdat=max(abs(ydata));
                 mindat=min(abs(ydata)); 
                 yi=hist(abs(ydata),num);
                 yyy=num*yi/((sum(yi))*(maxdat-mindat));  
                    xxx=mindat:(maxdat-mindat)/num:maxdat-(maxdat-mindat)/num;
                  pA=p*(xxx.^(p-1)).*exp(-(xxx/q).^p)./(q.^p);
                  pA=pA/max(pA); 
                 yyy=yyy/max(yyy); 
                 signal=ydata;
                 signal=signal-mean(signal);
                   [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                    psd_dat=psd_dat/(max(psd_dat));       % 归一化处理
                 powerf=1./(1+(abs(freqx)./f3db).^3);   %理论功率谱密度
        end   
    case 4 %K
        switch clasify(6)
            case 1  %高斯
                 sigmac = q;  
                 ydata=distribute_array;
                 num=100;
                 maxdat=max(abs(ydata));
                 mindat=min(abs(ydata)); 
                 yi=hist(abs(ydata),num);
                 yyy=num*yi/((sum(yi))*(maxdat-mindat));%由直方图求pdf，具体可参考“参考文献”文件夹中 
                 xxx=mindat:(maxdat-mindat)/num:maxdat-(maxdat-mindat)/num;%“频数图与概率密度曲线的问题”这个文件。
                 alpha=0.7071;
                 pA=2*((xxx/(2*alpha)).^sigmac).*besselk((sigmac-1),xxx/alpha)./(alpha*gamma(sigmac));%theory_value
                 yyy=yyy/max(yyy);
                 pA=pA/max(pA);
                 signal=ydata;
                 signal=signal-mean(signal);
                   [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                    psd_dat=psd_dat/(max(psd_dat));       % 归一化处理
                 powerf=exp(-(freqx).^2/(2*sigmaf.^2));%理论功率谱密度
            case 2  %柯西
                 sigmac = q;  
                 ydata=distribute_array;
                 num=100;
                 maxdat=max(abs(ydata));
                 mindat=min(abs(ydata)); 
                 yi=hist(abs(ydata),num);
                 yyy=num*yi/((sum(yi))*(maxdat-mindat));%由直方图求pdf，具体可参考“参考文献”文件夹中 
                 xxx=mindat:(maxdat-mindat)/num:maxdat-(maxdat-mindat)/num;%“频数图与概率密度曲线的问题”这个文件。
                 alpha=0.7071;
                 pA=2*((xxx/(2*alpha)).^sigmac).*besselk((sigmac-1),xxx/alpha)./(alpha*gamma(sigmac));%theory_value
                 yyy=yyy/max(yyy);
                 pA=pA/max(pA);
                 signal=ydata;
                 signal=signal-mean(signal);
                   [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                    psd_dat=psd_dat/(max(psd_dat));      % 归一化处理
                 powerf=1./(1+((freqx)./f3db).^2);   %理论功率谱密度
            case 3  %立方
                 sigmac = q;  
                 ydata=distribute_array;
                 num=100;
                 maxdat=max(abs(ydata));
                 mindat=min(abs(ydata)); 
                 yi=hist(abs(ydata),num);
                 yyy=num*yi/((sum(yi))*(maxdat-mindat));%由直方图求pdf，具体可参考“参考文献”文件夹中 
                 xxx=mindat:(maxdat-mindat)/num:maxdat-(maxdat-mindat)/num;%“频数图与概率密度曲线的问题”这个文件。
                 alpha=0.7071;
                 pA=2*((xxx/(2*alpha)).^sigmac).*besselk((sigmac-1),xxx/alpha)./(alpha*gamma(sigmac));%theory_value
                 yyy=yyy/max(yyy);
                 pA=pA/max(pA);
                 signal=ydata;
                 signal=signal-mean(signal);
                   [psd_dat,psd_dt,fc]=psd(signal,M,1000,100,'linear');
                    psd_dat=psd_dat/(max(psd_dat));       % 归一化处理
                 powerf=1./(1+(abs(freqx)./f3db).^3);   %理论功率谱密度
         end   
 end
 axes(handles.axes3);
 plot(freqx,psd_dat,'black-');
 title('杂波频谱');
 xlabel('频率/Hz');
 ylabel('归一化功率谱密度')
 %%%作出理想的功率谱曲线
 hold on
 plot(freqx,powerf,'r-');
 legend('估计值','理论值')
  axes(handles.axes2);
  plot(yyy,'black-');
  axis tight;
  title('杂波幅度谱');
  xlabel('幅度')
  ylabel('归一化概率密度')
  hold on
  plot(pA,'r-');
  legend('估计值','理论值');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% for i = 1 : re_num
%     time_y(i, fix(dis_num/2) : fix(dis_num/2)+size(sst,2)-1) = time_y(i, fix(dis_num/2) : fix(dis_num/2)+size(sst,2)-1) ;
% end
time_y=clutterdate((1:re_num),:);
dis_num=size(time_y,2);
axes(handles.axes4);
mesh((abs(time_y)));axis tight;xlabel('距离');  ylabel('脉冲');zlabel('杂波幅度'); title('杂波距离脉冲图')
st_small = sst;
time_out = time_y;
% len_num = max(length(st_small),size(time_out,2));
% MM = 2.^(nextpow2(len_num));
for i = 1 : re_num
%     st_small_fft = fft(st_small(i,:),MM);
%     temp1 = time_out(i, : );
%     time_out_fft(i, : ) = fft(temp1,MM);
%     patch1_fft = fft(patch1,MM);
time_out_ifft_press(i, : )=conv((time_out(i,:)),conj(fliplr(sst(i,:))));
%     time_out_ifft_press(i, : ) = ifft((time_out_fft(i, : )  .* conj(st_small_fft)),MM);
end%%%time_out_ifft_press为脉冲压后的数据
%  figure();mesh(abs(time_out_ifft_press))
time_out = time_out_ifft_press(: ,size(sst,2)+1: size(sst,2)+dis_num_L-1);
axes(handles.axes5);
mesh((abs(time_out/max(max(time_out)))));axis tight;xlabel('距离');  ylabel('脉冲');zlabel('杂波功率（dB）'); title('脉压后杂波距离脉冲图')
% time_out=time_out./max(max(time_out))-max(max(time_out));

for i = 1 : size(time_out,2)%%%%%%%%%MTD
    yy_time_fft_mtd(:,i) = (fft((time_out(:,i))));%%%
end
% yy_time_fft_mtd=yy_time_fft_mtd./max(max(yy_time_fft_mtd));
%  clear time_out;
x = 1:1:size(yy_time_fft_mtd,2);
y = linspace(-1,1,re_num);
axes(handles.axes6);
mesh(x,y,(abs(yy_time_fft_mtd))); axis tight;xlabel('距离'); ylabel('多普勒频率');zlabel('杂波功率');title('脉压后杂波距离-多普勒立体图')

 
clear yy_time_fft_mtd;
clear time_out;
% for i = 1 : size(time_y,2)%%%%%%%%%MTD
%     yy_time_fft_mtd(:,i) = fftshift(fft(time_y(:,i)));%%%
% end
% figure();
% mesh(abs(yy_time_fft_mtd))
% % 
% for i=1:size(time_y,2)
% Rc_clutter(:,:,i)=time_y(:,i)*time_y(:,i)';
% end
% Rc=zeros(re_num,re_num);
% for i=1:size(time_y,2)
%     Rc=Rc+Rc_clutter(:,:,i);
% end
% Rc_v=inv(Rc);
% psi=acos(linspace(-1,1,180));
% fd=linspace(-1/2,1/2,180);
% for s=1:length(psi)
%     for t=1:length(fd)
%         LL=exp(j*2*pi*(0:re_num-1)'*fd(t));
%         PP=exp(j*pi*cos(psi(s)));
%         S=kron(LL,PP);
%         Q1(s,t)=1/(S'*Rc_v*S);
%     end
% end
% axes(handles.axes6);
% A=max(max(abs(Q1))); 
% x=cos(psi);
% y=4*platform_v/lambda*x/prf;
% mesh(y,x,10*log10(abs(Q1)/A));   xlabel('2fd/fr');   ylabel('cos(\psi)'); zlabel('P/dB');
% axis([min(y) max(y) min(x) max(x) min(min(10*log10(abs(Q1)/A))) max(max(10*log10(abs(Q1)/A)))]);
% 
 guidata(hObject, handles);

% UIWAIT makes check_gui wait for user response (see UIRESUME)
% uiwait(handles.figure1);


% --- Outputs from this function are returned to the command line.
function varargout = check_gui_OutputFcn(hObject, eventdata, handles) 
% varargout  cell array for returning output args (see VARARGOUT);
% hObject    handle to figure
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)

% Get default command line output from handles structure
varargout{1} = handles.output;% --- Executes when figure1 is resized.
function figure1_ResizeFcn(hObject, eventdata, handles)
% hObject    handle to figure1 (see GCBO)
% eventdata  reserved - to be defined in a future version of MATLAB
% handles    structure with handles and user data (see GUIDATA)
