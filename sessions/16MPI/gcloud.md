@title{Google Cloud (gcloud) Quick Reference}
@subtitle{Compute Engine — VM management, SSH, storage, networking}

@h1{Authentication and projects}
@code{bash}
gcloud auth login
gcloud auth application-default login
gcloud auth list
gcloud config list
gcloud projects list
gcloud config set project PROJECT_ID
gcloud config get-value project

@h1{Regions, zones, CPUs and machine types}
@code{bash}
# List zones and regions
gcloud compute zones list
gcloud compute regions list

# List all VM instances in current project
gcloud compute instances list

# List available machine types in all zones
gcloud compute machine-types list

# List machine types in a specific zone
gcloud compute machine-types list --zones=us-east1-b

# Filter by CPU count
gcloud compute machine-types list --filter="guestCpus>=4"

# Describe a machine type
gcloud compute machine-types describe e2-standard-4 --zone=us-east1-b

# List available GPU types
gcloud compute accelerator-types list --zones=us-east1-b

# Check project quotas
gcloud compute project-info describe

@h1{Create a server}
@code{bash}
gcloud compute instances create myserver \
    --zone=us-east1-b \
    --machine-type=e2-standard-4 \
    --image-family=ubuntu-2404-lts-amd64 \
    --image-project=ubuntu-os-cloud \
    --boot-disk-size=50GB \
    --boot-disk-type=pd-balanced

# Create without external IP
gcloud compute instances create myserver \
    --zone=us-east1-b \
    --machine-type=e2-standard-4 \
    --image-family=ubuntu-2404-lts-amd64 \
    --image-project=ubuntu-os-cloud \
    --no-address

# Add startup script
gcloud compute instances create myserver \
    --zone=us-east1-b \
    --machine-type=e2-standard-4 \
    --image-family=ubuntu-2404-lts-amd64 \
    --image-project=ubuntu-os-cloud \
    --metadata-from-file=startup-script=startup.sh

@h1{4. SSH and file transfer}
@code{bash}
# Login
gcloud compute ssh myserver --zone=us-east1-b

# Login as specific user
gcloud compute ssh USERNAME@myserver --zone=us-east1-b

# Forward local port 8080 to server port 8080
gcloud compute ssh myserver --zone=us-east1-b \
    -- -L 8080:localhost:8080

# Copy file to server
gcloud compute scp localfile.txt myserver:~/ \
    --zone=us-east1-b

# Copy file from server
gcloud compute scp myserver:~/results.txt . \
    --zone=us-east1-b

# Copy directory
gcloud compute scp --recurse mydir myserver:~/ \
    --zone=us-east1-b

@h1{5. Start, stop, restart, delete}
@code{bash}
gcloud compute instances start myserver --zone=us-east1-b
gcloud compute instances stop myserver --zone=us-east1-b
gcloud compute instances reset myserver --zone=us-east1-b
gcloud compute instances delete myserver --zone=us-east1-b

# Describe instance
gcloud compute instances describe myserver --zone=us-east1-b

# Change machine size (VM must be stopped)
gcloud compute instances set-machine-type myserver \
    --machine-type=e2-standard-8 \
    --zone=us-east1-b

@h1{6. Disks and snapshots}
@code{bash}
# List disks
gcloud compute disks list

# Create disk
gcloud compute disks create mydisk \
    --size=100GB --zone=us-east1-b

# Delete disk
gcloud compute disks delete mydisk --zone=us-east1-b

# Create snapshot
gcloud compute disks snapshot mydisk \
    --snapshot-names=mysnapshot \
    --zone=us-east1-b

# List snapshots
gcloud compute snapshots list

@h1{7. Networking and firewall}
@code{bash}
# List firewall rules
gcloud compute firewall-rules list

# Allow HTTP
gcloud compute firewall-rules create allow-http \
    --allow=tcp:80 --target-tags=http-server

# Allow HTTPS
gcloud compute firewall-rules create allow-https \
    --allow=tcp:443 --target-tags=https-server

# List external IP addresses
gcloud compute instances list \
    --format="table(name,zone,networkInterfaces[0].accessConfigs[0].natIP)"

# List reserved IP addresses
gcloud compute addresses list

# Reserve static IP
gcloud compute addresses create my-ip --region=us-east1

@h1{8. Diagnostics and monitoring}
@code{bash}
# Serial console output
gcloud compute instances get-serial-port-output myserver \
    --zone=us-east1-b

# List operations
gcloud compute operations list

# List enabled APIs
gcloud services list --enabled

# List instances as JSON
gcloud compute instances list --format=json

# Custom table output
gcloud compute instances list \
    --format="table(name,zone,machineType,status)"

@h1{9. Useful machine configurations}
@table{sep=|,w=100%}
Machine type | vCPU | RAM
e2-micro | 2 shared | 1 GB
e2-small | 2 shared | 2 GB
e2-medium | 2 shared | 4 GB
e2-standard-2 | 2 | 8 GB
e2-standard-4 | 4 | 16 GB
e2-standard-8 | 8 | 32 GB
n2-standard-4 | 4 | 16 GB

@h1{10. Shell shortcuts}
@code{bash}
# Add to ~/.bashrc
export GCLOUD_ZONE=us-east1-b

alias vms='gcloud compute instances list'
alias zones='gcloud compute zones list'
alias disks='gcloud compute disks list'

function sshvm() {
    gcloud compute ssh "$1" --zone="$GCLOUD_ZONE"
}

function startvm() {
    gcloud compute instances start "$1" --zone="$GCLOUD_ZONE"
}

function stopvm() {
    gcloud compute instances stop "$1" --zone="$GCLOUD_ZONE"
}

# Activate shortcuts
source ~/.bashrc

@h1{11. Help and updates}
@code{bash}
gcloud components update
gcloud help
gcloud compute --help
gcloud compute instances create --help

@note{Important: instances list shows your existing VMs. machine-types list shows configurations available to your project. Project CPU quotas determine how many CPUs you can allocate.}