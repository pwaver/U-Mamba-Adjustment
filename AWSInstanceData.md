AWSInstanceData

## Current: Dataset440 low-dose queue (launched 2026-12-08)

Instance: i-07ce7606121253761  (g5.xlarge, Name=umamba-train-440, tag Project=umamba-train)
AMI: ami-012ba162b9cd2729c  (Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7, Ubuntu 22.04, 20260427)
Public IP: 34.200.243.179  (NOT an Elastic IP: changes after stop/start; look it up with
  aws ec2 describe-instances --instance-ids i-07ce7606121253761 --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
Disk: 300 GB gp3 root (deleted on terminate)
Key pair: umamba-train  (~/.ssh/umamba-train.pem)
Security group: sg-056bff230c6fd8c30 umamba-train-ssh (SSH from 99.117.236.157/32 only; add your IP when travelling)
IAM role / instance profile: umamba-training-instance-role (inline policy: read/write s3://angiowave-nnunet-datasets only)

Code on instance: ~/U-Mamba-Adjustment (git archive of branch train-440-lowdose; commit in .deployed_commit)
Data/results:     ~/nnunet/{raw,preprocessed,results}; logs ~/nnunet/{build,data,queue}.log

    ssh -i ~/.ssh/umamba-train.pem ubuntu@34.200.243.179
    tail -f ~/nnunet/queue.log
    docker logs -f $(docker ps -q | head -1)


Travel / new network (chosen over SSM Session Manager, 2026-12-09):
    aws ec2 authorize-security-group-ingress --region us-east-1 --group-id sg-056bff230c6fd8c30 \
      --protocol tcp --port 22 --cidr $(curl -s https://checkip.amazonaws.com)/32
    aws ec2 describe-instances --region us-east-1 --instance-ids i-07ce7606121253761 \
      --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
    # before leaving that network: same first command with revoke-security-group-ingress
  If a network blocks port 22, follow progress via S3 (results/ syncs every 10 min).

## Previous (Dataset430, April 2026; instance terminated)

AMI: ami-00613b158c7a09b63
Instance: i-062e3992e2d61ba72
Public IP: 34.203.34.66

--ipc=host (or --shm-size) is required for any PyTorch workload with num_workers > 0 in a container — it's not specific to nnU-Net or your image.

ssh -i ~/.ssh/umamba-train.pem ubuntu@34.203.34.66 \
  'nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader'

# Whole file
ssh -i ~/.ssh/umamba-train.pem ubuntu@34.203.34.66 \
  'cat /home/ubuntu/nnunet/results/Dataset430_Angio/nnUNetTrainerUMambaTSBot3__nnUNetPlans__3d_fullres/fold_0/training_log_2026_4_25_04_51_45.txt'

# Last 50 lines (usually what you actually want — recent epochs, current state)
ssh -i ~/.ssh/umamba-train.pem ubuntu@34.203.34.66 \
  'tail -50 /home/ubuntu/nnunet/results/Dataset430_Angio/nnUNetTrainerUMambaTSBot3__nnUNetPlans__3d_fullres/fold_0/training_log_2026_4_25_04_51_45.txt'
