function clutter = Reflect_volume_distribute_orbit(radar_time,Rmin,Rmax,rain_ratio,l,f3db,p,q,Va,x,y,z,clutter_x,clutter_y,clutter_z,Ru,prf, lambda, re_num,dis_step,azi_step,ele_step,c_velocity,distribute_array,clasify,theta_0,phi_0)
%%假定一个时间点内雷达基本不动
global beamform_flag;
global beam_form_f;
global borm_step_azi;
global borm_step_ele;
global theta0;
global phi0;
global distribute_array;
j=sqrt(-1);
c=3e8;
R0 = sqrt((x(1)-clutter_x)^2+(y(1)-clutter_y)^2+(z(1)-clutter_z)^2);%雷达到目标斜距
H  = z(1)-clutter_z; %雷达相对于主瓣指向中心的高度
Re = 8504e3;%地球半径
phi0 = asin(H/R0+(R0^2-H^2)/(2*R0*(Re+H))); %目标在惯性坐标系中的俯仰角
% Rmax=sqrt(2*H*Re);
R = Rmin+eps: dis_step : Rmax; 	% 各个距离环对应的斜
R_ref = Rmin+eps: dis_step : Ru+Rmin+eps;      % 无模糊参考距离门
if(Rmax-Rmin>Ru)
L  = length(R_ref)-1;      %距离门个数  
for i=1:length(R)
ind_p_num(i)=mod(i,L);
if(ind_p_num(i)==0);
    ind_p_num(i)=L;
end
end
else
  L=length(R);
  ind_p_num=linspace(1,L,L);
end
    %   -------  指向的方位角   -------
if (clutter_x-x(1)) > 0
    theta0 = atan((clutter_y-y(1))/(clutter_x-x(1)));
elseif (clutter_x-x(1)) == 0 && (clutter_y-y(1)) > 0
    theta0 = pi/2;
elseif (clutter_x-x(1)) == 0 && (clutter_y-y(1)) < 0
    theta0 = -pi/2;
elseif (clutter_x-x(1)) < 0
    theta0 = pi + atan((clutter_y-y(1))/(clutter_x-x(1)));
end
theta = theta0 + linspace(-180,180,2*pi/azi_step)/180*pi;
phi = phi0 + linspace(-180,180,2*pi/ele_step)/180*pi;
%---------------各散射单元天线方向图增益-------------
% theta_0=0.0873;
% phi_0=0.0873;
         % --- sinc 函数形成天线方向图 ---
% F1 = sin(2*pi/theta_0*(theta-theta0+eps))./(2*pi/theta_0*(theta-theta0+eps));
% F2 = sin(2*pi/phi_0*(phi-phi0+eps))./(2*pi/phi_0*(phi-phi0+eps));
% F = F2.'*F1;               % 单向工作时的天线方向图
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%----------------分布杂波序列生成——--------------------------
 switch clasify(6)%%幅度分布
          case 1%%瑞利
             distribute_array = Rayleigh_distribute(length(theta)*length(R)*length(phi),p, f3db,clasify);
          case 2%%对数
             distribute_array = Log_normal_distribute(length(theta)*length(R)*length(phi),p,q,f3db,clasify);
          case 3%%韦伯
             distribute_array  = Weibull_distribute(length(theta)*length(R)*length(phi),p,q, f3db,clasify);
          case 4%%K
             distribute_array  = K_distribute(length(theta)*length(R)*length(phi),q,f3db,clasify);
          otherwise
end  
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
temp = lambda / sqrt(((4*pi)^3));
patch_acreage=dis_step*azi_step*ele_step.*R.^2;%%反射v系数
reflect_patch = zeros(re_num,length(R)); % 单个相干处理时间内的杂波数据矩阵
clutter = zeros(re_num,L); % 单个相干处理时间内的杂波数据矩阵
reflect_patch_azi=zeros(re_num,length(theta));
distribute_array = reshape(distribute_array,length(R),length(theta),length(phi));
patch = zeros(re_num,length(phi));
sigma0 = Clo_rain_sigma0(rain_ratio, lambda, clasify);
patch1=[];
for n = 1 : length(R) 
    for m = 1 : length(theta)
        for w=1:length(phi)
           Vx_dop=Va(1).*cos(phi(w)).*cos(theta(m));
           Vy_dop=Va(2).*cos(phi(w)).*sin(theta(m));
           Vz_dop=-Va(3).*sin(phi(w));
           dopple_f = 2.*(Vx_dop+Vy_dop-Vz_dop)./lambda+2*c_velocity/lambda;
%            if(abs(F(w,m))<1e-8)
%                F(w,m)=1e-8;
%            end
           theta_phi(1)=theta(m);
           theta_phi(2)=phi(w);
           if(beamform_flag)
            theta_num = floor((theta_phi(1)-theta0+pi)./borm_step_azi);
            if(theta_num>floor(2*pi/borm_step_azi))theta_num=floor(2*pi/borm_step_azi);end
            if(theta_num==0)theta_num=1;end
            phi_num = floor((theta_phi(2)-phi0+pi)./borm_step_ele);
            if(phi_num>floor(2*pi/borm_step_ele))phi_num=floor(2*pi/borm_step_ele);end
            if(phi_num==0)phi_num=1;end
            F(w,m) = beam_form_f(phi_num,theta_num);
           else
            F(w,m)=Antena_gain(theta0,phi0,theta_0,phi_0, theta_phi);
           end
           patch(:,w) = temp *sqrt( sigma0* patch_acreage(n)) * F(w,m)*distribute_array(n,m,w)/ (R(n).^2)*exp(j*2*pi*dopple_f*radar_time(l)).*exp(j*2*pi*dopple_f*(((1:re_num)'-1)/prf));    
        end 
           reflect_patch_azi(:,m)=sum(patch,2);
    end
           reflect_patch(:,n)=sum(reflect_patch_azi,2);
        clutter(:,ind_p_num(n)) = clutter(:,ind_p_num(n)) + reflect_patch(:,n);
        waitbar(n/length(R));
end
%     patch = sum(patch,4);
%     patch = sum(patch,3);
% for n = 1 : length(R) 
%     clutter(:,ind_p_num(n)) = clutter(:,ind_p_num(n)) + patch(:,n);
% end
    %%
% % ********** 杂波回波数据生成 ************
%     time_y= zeros(re_num,size(sst,2)+size(reflect_patch,2)-1);
%     for i = 1 : re_num
%         time_y(i,:) = conv(reflect_patch(i, :),sst(i,:));%i+1
%     end
%   
%     clutterdate=cat(1,clutterdate,time_y);
% end
%%%%%%%%%%%%%%%%%%%%
% global sst;

  % ********** 杂波回波数据生成 ************
%     time_y= zeros(100,size(sst,2)+size(clutter,2)-1);
%     for i = 1 : 100
%         time_y(i,:) = conv(clutter(i, :),sst(i,:));%i+1
%     end
%     clear time_y;

% %%%%%%%%%%%%%%%%%%%
% figure();
%  mesh((abs(clutter)));axis tight;xlabel('距离');  ylabel('脉冲');zlabel('杂波功率（dB）'); title('杂波距离脉冲图')
% figure(2);
%  mesh((abs(time_y)));axis tight;xlabel('距离');  ylabel('脉冲');zlabel('杂波功率（dB）'); title('杂波距离脉冲图')
%  clear yy;
%  for i = 1 : 100
%      yy(i,:) = conv(time_y(i,:),conj(sst(i,:)));
%  end
%  figure(3); 
%  mesh((abs(yy))); axis tight;xlabel('距离'); ylabel('脉冲多普勒');title('时域处理的杂波')
