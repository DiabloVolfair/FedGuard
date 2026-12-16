terraform {
  required_version = ">= 1.6"
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 5.80" }
    random = { source = "hashicorp/random", version = "~> 3.6" }
  }
  # State is kept on your laptop (terraform.tfstate in this folder). Do not delete it
  # while the AWS resources exist: it is how `terraform destroy` knows what to remove.
}

provider "aws" {
  region  = var.region
  profile = var.aws_profile
  default_tags {
    tags = { Project = "FedGuard", ManagedBy = "Terraform" }
  }
}

data "aws_caller_identity" "me" {}
data "aws_availability_zones" "available" { state = "available" }
